#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 Wav2Vec2 的语音伪造检测器
供 webapp 使用的推理模块
"""

import os
import numpy as np
import librosa
import torch
import torch.nn as nn
import subprocess
import uuid
import torchaudio
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor


class Wav2Vec2ForForgeryDetection(nn.Module):
    """基于 Wav2Vec2 的语音伪造检测模型"""
    
    def __init__(self, pretrained_model_name="TencentGameMate/chinese-wav2vec2-large", num_classes=2):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(pretrained_model_name)
        hidden_size = self.wav2vec2.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values=input_values, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        pooled = hidden_states.mean(dim=1)
        return self.classifier(pooled)


class VoiceDetector:
    """基于 Wav2Vec2 的语音伪造检测器"""
    
    def __init__(self, model_path=None):
        """
        初始化检测器
        
        参数:
        - model_path: 模型文件路径，默认为 models/best_model.pt
        """
        self.model = None
        self.feature_extractor = None
        self.device = None
        self.sample_rate = 16000
        self.max_length = 10 * self.sample_rate  # 10秒
        
        if model_path is None:
            # 默认模型路径（相对于 webapp 目录）
            model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pt')
        
        self.model_path = model_path
        self.load_model()
    
    def load_model(self):
        """加载训练好的 Wav2Vec2 模型"""
        try:
            # 自动选择设备
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"🖥️ 使用设备: {self.device}")
            
            if os.path.exists(self.model_path):
                print(f"📥 加载模型: {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location=self.device)
                config = checkpoint["model_config"]
                
                self.model = Wav2Vec2ForForgeryDetection(
                    pretrained_model_name=config["pretrained_model_name"],
                    num_classes=config["num_classes"],
                )
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.model.to(self.device)
                self.model.eval()
                
                # 加载特征提取器
                model_name = config.get("pretrained_model_name", "TencentGameMate/chinese-wav2vec2-large")
                
                # 检查本地是否有预训练模型（相对于 webapp 目录的上上级，或绝对路径）
                # 注意：voice_detector.py 在 webapp/ 下，pretrained_models 在根目录下
                root_dir = os.path.join(os.path.dirname(__file__), '..')
                local_model_path = os.path.join(root_dir, "pretrained_models", "chinese-wav2vec2-large")
                
                if os.path.exists(local_model_path):
                    print(f"📥 使用本地特征提取器配置: {local_model_path}")
                    model_name = local_model_path
                
                self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
                
                print("✅ Wav2Vec2 模型加载成功")
            else:
                print(f"⚠️ 模型文件不存在: {self.model_path}")
                print("请先运行 train_model.py 训练模型")
                self.model = None
                self.feature_extractor = None
                
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            self.model = None
            self.feature_extractor = None
    
    def preprocess_audio(self, audio_path):
        """预处理音频文件（使用 ffmpeg 统一格式）"""
        temp_wav_path = None
        
        try:
            # 检查是否需要转码：如果你是非 .wav 文件，或者虽然是 .wav 但为了稳健性
            # 我们对所有非 wav 文件，或者 torchaudio 读取失败的文件使用 ffmpeg 转码
            # 为了解决 M4A 误判问题，我们强制将非 WAV 格式转换为标准的 PCM 16kHz WAV
            
            ext = os.path.splitext(audio_path)[1].lower()
            if ext != '.wav':
                print(f"🔄 检测到非 WAV 格式 ({ext})，启动 FFmpeg 转码...")
                
                # 生成临时文件名
                temp_wav_path = os.path.join(os.path.dirname(audio_path), f"temp_{uuid.uuid4()}.wav")
                
                # 使用 ffmpeg 转码: -i 输入 -ac 1 (单声道) -ar 16000 (采样率) -acodec pcm_s16le (编码) -y (覆盖)
                cmd = [
                    'ffmpeg', '-y', '-v', 'quiet',
                    '-i', audio_path,
                    '-ac', '1',
                    '-ar', str(self.sample_rate),
                    '-acodec', 'pcm_s16le',
                    temp_wav_path
                ]
                
                # 执行命令
                subprocess.run(cmd, check=True)
                print(f"✅ FFmpeg 转码完成: {temp_wav_path}")
                
                # 加载转码后的 WAV
                waveform, sr = torchaudio.load(temp_wav_path)
            else:
                # 如果是 wav，尝试直接加载
                try:
                    waveform, sr = torchaudio.load(audio_path)
                except Exception:
                    # 如果直接加载失败（可能是损坏的 wav 或特殊编码），也尝试 ffmpeg 修复
                    temp_wav_path = os.path.join(os.path.dirname(audio_path), f"temp_{uuid.uuid4()}.wav")
                    cmd = ['ffmpeg', '-y', '-v', 'quiet', '-i', audio_path, '-ac', '1', '-ar', str(self.sample_rate), '-acodec', 'pcm_s16le', temp_wav_path]
                    subprocess.run(cmd, check=True)
                    waveform, sr = torchaudio.load(temp_wav_path)

        except Exception as e:
            print(f"❌ 音频预处理失败: {e}")
            # 如果 ffmpeg 失败，尝试最后的 librosa 回退
            try:
                audio_np, sr = librosa.load(audio_path, sr=self.sample_rate)
                waveform = torch.from_numpy(audio_np).unsqueeze(0)
            except Exception as librosa_e:
                raise e
        
        finally:
            # 清理临时文件
            if temp_wav_path and os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
        
        # 确保是单声道 (ffmpeg 已经做了，但双重保险)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # 重采样 (ffmpeg 已经做了，但双重保险)
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # 裁剪或填充
        waveform = waveform.squeeze(0)
        if len(waveform) > self.max_length:
            waveform = waveform[:self.max_length]
        elif len(waveform) < self.max_length:
            padding = torch.zeros(self.max_length - len(waveform))
            waveform = torch.cat([waveform, padding])
        
        # 特征提取
        inputs = self.feature_extractor(
            waveform.numpy(),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        
        return inputs.input_values
    
    def extract_features_for_analysis(self, audio_path):
        """提取用于分析报告的传统特征"""
        try:
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # MFCC特征
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            mfcc_mean_avg = float(np.mean([np.mean(mfcc[i]) for i in range(13)]))
            mfcc_std_avg = float(np.mean([np.std(mfcc[i]) for i in range(13)]))
            
            # 频谱特征
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
            zcr = librosa.feature.zero_crossing_rate(audio)
            
            return {
                'mfcc_mean_avg': mfcc_mean_avg,
                'mfcc_std_avg': mfcc_std_avg,
                'spectral_centroid_mean': float(np.mean(spectral_centroids)),
                'spectral_centroid_std': float(np.std(spectral_centroids)),
                'spectral_bandwidth_mean': float(np.mean(spectral_bandwidth)),
                'zero_crossing_rate_mean': float(np.mean(zcr)),
            }
        except Exception as e:
            print(f"特征提取失败: {e}")
            return {}
    
    def predict(self, audio_path):
        """
        预测音频是否为伪造
        使用 Wav2Vec2 深度学习模型进行判定
        
        返回:
        - result: 预测结果字典
        - error: 错误信息（如果有）
        """
        try:
            if self.model is None or self.feature_extractor is None:
                return None, "模型未加载，请先运行 train_model.py 训练模型"
            
            # 预处理音频
            input_values = self.preprocess_audio(audio_path)
            input_values = input_values.to(self.device)
            
            # 推理
            with torch.no_grad():
                logits = self.model(input_values)
                probs = torch.softmax(logits, dim=1)
            
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_class].item()
            real_prob = probs[0, 0].item()
            fake_prob = probs[0, 1].item()
            
            is_fake = bool(pred_class)
            
            # 提取传统特征用于分析报告
            feature_analysis = self.extract_features_for_analysis(audio_path)
            feature_analysis['source'] = 'Wav2Vec2 Deep Learning Model'
            feature_analysis['anomalies'] = []
            feature_analysis['decision_factors'] = []
            
            return {
                'is_fake': is_fake,
                'confidence': confidence,
                'real_probability': real_prob,
                'fake_probability': fake_prob,
                'risk_factors': [],  # 深度学习模式默认无显式规则因子，需初始化以避免 KeyError
                'features': feature_analysis,
                'feature_importance': None
            }, None

        except Exception as e:
            print(f"预测失败: {e}")
            import traceback
            traceback.print_exc()
            return None, f"预测失败: {e}"
    
    def predict_tier1_mfcc(self, audio_path):
        """
        Tier 1 检测：仅使用 MFCC 传统特征进行快速风险评估
        适用于普通用户，无需深度学习模型
        
        判定规则 (基于统计经验):
        - MFCC 标准差 < 8: 高风险 (合成语音通常变化较小)
        - MFCC 标准差 8-12: 中风险
        - MFCC 标准差 > 12: 低风险 (自然语音变化丰富)
        - 频谱质心异常 (< 500 或 > 3500): 风险上升
        - 过零率异常 (< 0.02 或 > 0.25): 风险上升
        
        返回:
        - result: 检测结果字典
        - error: 错误信息（如果有）
        """
        try:
            # 提取特征
            features = self.extract_features_for_analysis(audio_path)
            
            if not features:
                return None, "特征提取失败"
            
            # 风险评分 (0-100, 越高越可能是伪造)
            risk_score = 0
            risk_factors = []
            
            mfcc_std = features.get('mfcc_std_avg', 0)
            spec_cent = features.get('spectral_centroid_mean', 0)
            spec_bw = features.get('spectral_bandwidth_mean', 0)  # 新增带宽检查
            zcr = features.get('zero_crossing_rate_mean', 0)
            
            # 1. MFCC 标准差判定 (反映语音的自然波动性)
            # 低级伪造特征：由于拼接或机械合成，可能导致方差极小(平淡)或极大(杂乱/噪声)
            if mfcc_std < 8:
                risk_score += 60
                risk_factors.append("MFCC变化极低 (机械感/合成痕迹)")
            elif mfcc_std < 12:
                risk_score += 30
                risk_factors.append("MFCC变化偏低")
            elif mfcc_std > 25:  # 新增: 针对噪声音频或拼接伪造
                risk_score += 50
                risk_factors.append("MFCC变化异常剧烈 (可能含强噪声/拼接)")
            elif mfcc_std > 20:
                risk_score += 20
                risk_factors.append("MFCC变化偏高")

            # 2. 频谱带宽判定 (新增)
            # 低级伪造往往采样率低或高频缺失，导致带宽窄
            if spec_bw < 1600:
                risk_score += 40
                risk_factors.append("频带宽度过窄 (低质量/高频缺失)")
            
            # 3. 频谱质心判定
            if spec_cent < 500:
                risk_score += 20
                risk_factors.append("频谱质心过低 (沉闷)")
            elif spec_cent > 3500:
                risk_score += 20
                risk_factors.append("频谱质心过高 (刺耳)")
            
            # 4. 过零率判定
            if zcr < 0.02:
                risk_score += 20
                risk_factors.append("过零率过低 (过于平滑)")
            elif zcr > 0.25:
                risk_score += 20
                risk_factors.append("过零率过高 (噪声过多)")
            
            # 限制风险分数范围
            risk_score = min(100, max(0, risk_score))
            
            # 判定结果 (严格模式：Tier 1 是第一道防线，宁可错杀不可放过)
            if risk_score >= 50:  # 降低阈值，>=50 即判为 Fake
                risk_level = 'high'
                is_fake = True
                confidence = risk_score / 100
            elif risk_score >= 30:
                risk_level = 'medium'
                is_fake = True   # 中风险也作为疑似伪造处理，提示用户升级 Tier 2
                confidence = 0.6 + (risk_score / 200) # 0.6 ~ 0.8
            else:
                risk_level = 'low'
                is_fake = False
                confidence = 1 - (risk_score / 100)
            
            features['source'] = 'MFCC Statistical Analysis (Tier 1)'
            features['anomalies'] = risk_factors
            features['decision_factors'] = risk_factors
            
            return {
                'is_fake': is_fake,
                'confidence': confidence,
                'risk_score': risk_score,
                'risk_level': risk_level,
                'risk_factors': risk_factors,
                'features': features,
                'tier': 1,
                'feature_importance': None
            }, None
            
        except Exception as e:
            print(f"Tier 1 检测失败: {e}")
            import traceback
            traceback.print_exc()
            return None, f"检测失败: {e}"

