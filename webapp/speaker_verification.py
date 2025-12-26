#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
声纹验证模块 (Speaker Verification - Tier 3)
基于 SpeechBrain ECAPA-TDNN 模型实现声纹比对
"""

import os
import numpy as np
import torch
import torchaudio
from typing import Optional, Tuple
import pickle
import subprocess
import uuid

# 尝试导入 SpeechBrain，如果不存在则使用简化实现
try:
    from speechbrain.inference.speaker import EncoderClassifier
    SPEECHBRAIN_AVAILABLE = True
except ImportError:
    SPEECHBRAIN_AVAILABLE = False
    print("[WARN] SpeechBrain not installed, using simplified speaker verification")


class SpeakerVerifier:
    """声纹验证器"""
    
    def __init__(self, model_dir: str = "pretrained_models/speaker_verification"):
        """
        初始化声纹验证器
        
        参数:
        - model_dir: 模型存储目录
        """
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.similarity_threshold = 0.70  # 声纹相似度阈值
        
        os.makedirs(model_dir, exist_ok=True)
        self._load_model()
    
    def _load_model(self):
        """加载声纹嵌入模型"""
        if SPEECHBRAIN_AVAILABLE:
            try:
                # 使用 SpeechBrain 的 ECAPA-TDNN 模型
                self.model = EncoderClassifier.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    savedir=self.model_dir,
                    run_opts={"device": str(self.device)}
                )
                print(f"[INFO] SpeechBrain ECAPA-TDNN loaded on {self.device}")
            except Exception as e:
                print(f"[WARN] Failed to load SpeechBrain model: {e}")
                self.model = None
        else:
            self.model = None
    
    def extract_embedding(self, audio_path: str) -> Optional[np.ndarray]:
        """
        从音频文件提取声纹嵌入向量
        
        参数:
        - audio_path: 音频文件路径
        
        返回:
        - embedding: 192维声纹向量 (ECAPA-TDNN) 或 None
        """
        if self.model is None:
            # 简化实现：使用 MFCC 作为声纹特征
            return self._extract_simple_embedding(audio_path)
        
        try:
            # 使用 ffmpeg 转换为临时 WAV (16kHz, mono) 以确保兼容性
            ext = os.path.splitext(audio_path)[1].lower()
            temp_wav_path = None
            
            # 如果不是 wav 或处理出错，使用 ffmpeg 转码
            # 为了稳健性，默认先尝试直接加载，失败则转码，或者对于压缩格式直接转码
            # 这里采用稳健策略：非 wav 直接转码，wav 尝试加载失败再转码
            
            needs_conversion = ext != '.wav'
            
            if not needs_conversion:
                try:
                    signal, sr = torchaudio.load(audio_path)
                    # 检查采样率和通道
                    if sr != 16000 or signal.shape[0] > 1:
                        # 内存中重采样/混合是可行的，但 torchaudio 加载可能已经失败
                         pass 
                except:
                    needs_conversion = True
            
            if needs_conversion:
                temp_wav_path = os.path.join(os.path.dirname(audio_path), f"temp_vp_{uuid.uuid4()}.wav")
                cmd = [
                    'ffmpeg', '-y', '-v', 'quiet',
                    '-i', audio_path,
                    '-ac', '1',
                    '-ar', '16000',
                    '-acodec', 'pcm_s16le',
                    temp_wav_path
                ]
                subprocess.run(cmd, check=True)
                load_path = temp_wav_path
            else:
                load_path = audio_path

            # 加载预处理后的音频
            signal, sr = torchaudio.load(load_path)
            
            # 清理临时文件
            if temp_wav_path and os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            
            # 重采样 (双重保险)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                signal = resampler(signal)
            
            # 转为单声道
            if signal.shape[0] > 1:
                signal = signal.mean(dim=0, keepdim=True)
            
            # 提取嵌入
            with torch.no_grad():
                embedding = self.model.encode_batch(signal.to(self.device))
                embedding = embedding.squeeze().cpu().numpy()
            
            return embedding
            
        except Exception as e:
            print(f"[ERROR] Failed to extract embedding: {e}")
            if 'temp_wav_path' in locals() and temp_wav_path and os.path.exists(temp_wav_path):
                 os.remove(temp_wav_path)
            return None
    
    def _extract_simple_embedding(self, audio_path: str) -> Optional[np.ndarray]:
        """简化的声纹提取（当 SpeechBrain 不可用时）"""
        try:
            import librosa
            
            # 加载音频
            y, sr = librosa.load(audio_path, sr=16000)
            
            # 提取 MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            
            # 计算统计特征作为简化嵌入
            embedding = np.concatenate([
                mfcc.mean(axis=1),      # 40维
                mfcc.std(axis=1),       # 40维
                np.percentile(mfcc, [25, 50, 75], axis=1).flatten()  # 120维
            ])
            
            # L2 归一化
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            return embedding
            
        except Exception as e:
            print(f"[ERROR] Simple embedding extraction failed: {e}")
            return None
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        计算两个声纹向量的余弦相似度
        
        返回:
        - similarity: 0-1 之间的相似度分数
        """
        if embedding1 is None or embedding2 is None:
            return 0.0
        
        # L2 归一化
        e1 = embedding1 / (np.linalg.norm(embedding1) + 1e-8)
        e2 = embedding2 / (np.linalg.norm(embedding2) + 1e-8)
        
        # 余弦相似度
        similarity = float(np.dot(e1, e2))
        
        # 缩放到 0-1 范围
        similarity = (similarity + 1) / 2
        
        return similarity
    
    def verify(self, audio_path: str, reference_embedding: np.ndarray) -> Tuple[bool, float]:
        """
        验证音频是否与参考声纹匹配
        
        参数:
        - audio_path: 待验证音频路径
        - reference_embedding: 参考声纹向量
        
        返回:
        - (is_match, similarity): 是否匹配，相似度分数
        """
        # 提取当前音频的声纹
        current_embedding = self.extract_embedding(audio_path)
        
        if current_embedding is None:
            return False, 0.0
        
        # 计算相似度
        similarity = self.compute_similarity(current_embedding, reference_embedding)
        
        # 判定是否匹配
        is_match = similarity >= self.similarity_threshold
        
        return is_match, similarity
    
    def embedding_to_bytes(self, embedding: np.ndarray) -> bytes:
        """将嵌入向量序列化为字节"""
        return pickle.dumps(embedding)
    
    def bytes_to_embedding(self, data: bytes) -> np.ndarray:
        """从字节反序列化嵌入向量"""
        return pickle.loads(data)


# 全局实例
_verifier_instance = None

def get_verifier() -> SpeakerVerifier:
    """获取全局声纹验证器实例"""
    global _verifier_instance
    if _verifier_instance is None:
        _verifier_instance = SpeakerVerifier()
    return _verifier_instance
