#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音伪造检测 Web 应用 (v2.0)
支持用户认证、分级检测、后台管理
"""

# [CRITICAL] 修复 Windows 平台上的 MIME 类型问题
# 必须在 Flask 及其他模块导入之前执行
import mimetypes
mimetypes.add_type('application/javascript', '.js')
mimetypes.add_type('text/css', '.css')

import os
import sys
import numpy as np
import librosa
import librosa
from flask import Flask, request, render_template, jsonify, send_from_directory, redirect, url_for, flash
from flask_login import LoginManager, login_required, current_user
from werkzeug.utils import secure_filename

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import security_utils
from models import db, User, AuditLog, init_db
from voice_detector import VoiceDetector
from routes.auth import auth_bp
from routes.admin import admin_bp
from routes.voiceprint import voiceprint_bp
from speaker_verification import get_verifier
from models import VoicePrint
from models import VoicePrint
from report_generator import ReportGenerator
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_talisman import Talisman

# 创建 Flask 应用
# 禁用默认静态文件服务，使用自定义路由处理 (修复 Windows MIME 类型问题)
app = Flask(__name__, static_folder=None)
csrf = CSRFProtect(app)

# 注册蓝图
# Note: Platform blueprint registered below
app.register_blueprint(auth_bp)
app.register_blueprint(admin_bp)
app.register_blueprint(voiceprint_bp)
from routes.platform import platform_bp
app.register_blueprint(platform_bp)

# 安全配置 (Talisman)
csp = {
    'default-src': '\'self\'',
    'script-src': '\'self\' \'unsafe-inline\'', # 允许内联脚本 (用于我们的 index.html 逻辑)
    'style-src': '\'self\' \'unsafe-inline\'',  # 允许内联样式
    'img-src': '\'self\' data:',               # 允许 Base64 图片 (频谱图)
}
Talisman(app, content_security_policy=csp, force_https=False) # 开发环境 force_https=False

# 速率限制 (Limiter)
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://"
)

# 配置
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(os.path.dirname(__file__), 'db.sqlite')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# 会话安全配置
app.config['SESSION_COOKIE_HTTPONLY'] = True # 防止 JS 读取 Cookie
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax' # 防止 CSRF
# app.config['SESSION_COOKIE_SECURE'] = True # 生产环境开启 (需要 HTTPS)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
REPORT_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'reports')  # 报告保存目录
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'flac', 'ogg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER

# 确保目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# 初始化报告生成器
report_gen = ReportGenerator(output_dir=REPORT_FOLDER)

# 初始化语音检测器
try:
    detector = VoiceDetector()
    print("模型加载成功")
except Exception as e:
    print(f"模型加载失败: {e}")
    detector = None

# 初始化数据库
db.init_app(app)

# 初始化 Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'auth.login'
login_manager.login_message = '请先登录'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# 修复 Windows 平台静态文件 MIME 类型问题
@app.after_request
def fix_mime_types(response):
    """修复静态文件的 MIME 类型"""
    if response.content_type and response.content_type.startswith('text/plain'):
        # 检查请求路径
        from flask import request
        if request.path.endswith('.js'):
            response.headers['Content-Type'] = 'application/javascript; charset=utf-8'
        elif request.path.endswith('.css'):
            response.headers['Content-Type'] = 'text/css; charset=utf-8'
        elif request.path.endswith('.json'):
            response.headers['Content-Type'] = 'application/json; charset=utf-8'
    return response


def create_spectrogram(audio_path):
    """创建频谱图"""
    try:
        audio, sr = librosa.load(audio_path, sr=16000)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Audio Analysis', fontsize=16)
        
        # 时域波形
        time = np.linspace(0, len(audio)/sr, len(audio))
        axes[0, 0].plot(time, audio)
        axes[0, 0].set_title('Time Domain Waveform')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].grid(True)
        
        # 频谱图
        D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
        img = axes[0, 1].imshow(D, aspect='auto', origin='lower', cmap='viridis')
        axes[0, 1].set_title('Spectrogram')
        plt.colorbar(img, ax=axes[0, 1])
        
        # MFCC特征
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        img2 = axes[1, 0].imshow(mfcc, aspect='auto', origin='lower', cmap='viridis')
        axes[1, 0].set_title('MFCC Features')
        plt.colorbar(img2, ax=axes[1, 0])
        
        # 色度特征
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        img3 = axes[1, 1].imshow(chroma, aspect='auto', origin='lower', cmap='viridis')
        axes[1, 1].set_title('Chroma Features')
        plt.colorbar(img3, ax=axes[1, 1])
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        plt.close()
        
        return img_base64
        
    except Exception as e:
        print(f"创建频谱图失败: {e}")
        return None


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/health')
def health():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.model is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/style.css')
def serve_css():
    """提供CSS文件"""
    return send_from_directory('templates', 'style.css')


@app.route('/static/<path:filename>', endpoint='static')
def serve_static(filename):
    """自定义静态文件路由，修复 MIME 类型问题"""
    from flask import make_response
    static_folder = os.path.join(os.path.dirname(__file__), 'static')
    response = make_response(send_from_directory(static_folder, filename))
    
    # 根据文件扩展名设置正确的 MIME 类型
    if filename.endswith('.js'):
        response.headers['Content-Type'] = 'application/javascript; charset=utf-8'
    elif filename.endswith('.css'):
        response.headers['Content-Type'] = 'text/css; charset=utf-8'
    elif filename.endswith('.json'):
        response.headers['Content-Type'] = 'application/json; charset=utf-8'
    
    return response


@app.route('/upload', methods=['POST'])
@login_required # 需要登录
def upload():
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify({'error': '没有上传文件'}), 400
            
        file = request.files['file']
        
        # 检查文件名是否为空
        if file.filename == '':
            return jsonify({'error': '未选择文件'}), 400
            
        if file:
            filename = secure_filename(file.filename)
            
            # 检查文件后缀
            if not ('.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS):
                return jsonify({'error': '不支持的文件格式'}), 400
    
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # 保存文件
            file.save(filepath)
            print(f"文件保存成功: {filepath}")
    
            # 根据用户角色选择检测方式
            user_role = current_user.role if current_user.is_authenticated else 'user'
            if current_user.is_authenticated and current_user.is_vip():
                # 企业用户 (VIP/Admin 或 企业成员): 使用深度学习完整检测
                # 确定检测身份 (如果是子账号，记录为成员操作)
                operator_identity = f"{current_user.username} (Member)" if current_user.parent_id else current_user.username
                print(f"[Tier 2] 企业用户 {operator_identity} 使用深度学习检测")
                result, error = detector.predict(filepath)
                detection_tier = 'tier2'
    
                # Tier 3: 声纹验证 (仅当 Tier 2 判定为真，且用户已注册声纹时)
                if not error and not result['is_fake']:
                    vp = VoicePrint.query.filter_by(user_id=current_user.id).first()
                    if vp:
                        print(f"[Tier 3] 进行声纹验证...")
                        verifier = get_verifier()
                        # 提取当前声纹
                        current_emb = verifier.extract_embedding(filepath)
                        # 获取基准声纹
                        ref_emb = verifier.bytes_to_embedding(vp.embedding)
                        
                        if current_emb is not None:
                            similarity = verifier.compute_similarity(current_emb, ref_emb)
                            is_match = similarity >= verifier.similarity_threshold
                            
                            print(f"       相似度: {similarity:.4f} (阈值: {verifier.similarity_threshold})")
                            
                            # 如果声纹不匹配，标记为身份验证失败，但不视为伪造语音
                            if not is_match:
                                # result['is_fake'] 保持不可变 (因为能进到这里说明 Tier 2 判定为真)
                                result['is_verify_fail'] = True
                                result['risk_level'] = 'medium' # 风险等级设为中等，提示身份异常
                                result['risk_score'] = 75
                                result['risk_factors'].append(f"声纹验证失败 (相似度: {similarity:.2f})")
                                detection_tier = 'tier3'
                                print("       ⚠️ 声纹验证失败 (非本人)")
                            else:
                                result['is_verify_passed'] = True # 新增标志：明确标识为声纹验证通过
                                result['risk_factors'].append(f"声纹验证通过 (相似度: {similarity:.2f})")
                                detection_tier = 'tier3'
                                print("       ✅ 声纹验证通过！")
                        else:
                             print("       [WARN] 无法提取当前声纹")
                    else:
                        print("       [WARN] 用户未注册声纹，强制拒绝")
                        # 强制声纹验证：未录入声纹视为验证失败（高安全模式）
                        result['is_verify_fail'] = True
                        result['risk_level'] = 'high' 
                        result['risk_score'] = 85
                        result['risk_factors'].append("未录入声纹基准，无法进行身份验证")
                        detection_tier = 'tier3'
                        print("       ⚠️ 拒绝访问：未录入声纹")
            else:
                # 普通用户: 使用 MFCC 快速检测
                print(f"[Tier 1] 普通用户 {current_user.username} 使用 MFCC 检测")
                result, error = detector.predict_tier1_mfcc(filepath)
                detection_tier = 'tier1'
            
            if error:
                print(f"检测失败: {error}")
                return jsonify({'error': error}), 500
    
            print(f"检测成功: {result}")
            
            # 将检测层级写入结果对象，供报告生成器使用
            result['tier'] = detection_tier
    
            # 计算文件哈希
            file_hash = security_utils.calculate_file_hash(filepath)
            
            # Determine result category for audit log
            audit_result = 'real'
            if result['is_fake']:
                audit_result = 'fake'
            elif result.get('is_verify_fail'):
                audit_result = 'suspicious'

            # 记录到数据库审计日志
            audit_log = AuditLog(
                user_id=current_user.id,
                action='detection',
                filename=file.filename,
                result=audit_result,
                confidence=result['confidence'],
                detection_tier=detection_tier,
                ip_address=request.remote_addr,
                details=str(result) # 简单存储结果
            )
            db.session.add(audit_log)
            db.session.commit()
    
            # 创建频谱图 (仅企业用户)
            spectrogram = None
            user_role = current_user.role if current_user.is_authenticated else 'user'
            if current_user.is_authenticated and current_user.is_vip():
                spectrogram = create_spectrogram(filepath)
                
            # 生成取证报告 (所有检测均生成，作为审计证据)
            try:
                # 构造风险评估对象
                # 构造风险评估对象
                risk_level = result.get('risk_level', 'HIGH' if result['is_fake'] else 'LOW').upper()
                
                if result.get('is_fake'):
                    rec_message = '检测到伪造风险'
                    rec_action = '拒绝访问并记录日志'
                elif result.get('is_verify_fail'):
                     if "未录入" in str(result.get('risk_factors', [])):
                         rec_message = '身份验证无法进行 (未录入声纹)'
                         rec_action = '拒绝访问 (请先在系统录入声纹)'
                     else:
                         rec_message = '身份验证失败 (非本人)'
                         rec_action = '拒绝访问 (身份不符)'
                else:
                    rec_message = '样本验证通过'
                    rec_action = '允许访问'
    
                risk_assessment = {
                    'level': risk_level,
                    'recommendation': {
                        'message': rec_message,
                        'action': rec_action
                    }
                }
                
                # 构造文件信息
                file_info_report = {
                    'filename': file.filename,
                    'hash': file_hash,
                    'spectrogram': spectrogram # Base64 字符串
                }
                
                # 生成报告
                report_path, report_filename = report_gen.generate_html_report(result, file_info_report, risk_assessment)
                report_url = url_for('static', filename=f'reports/{report_filename}')
                print(f"报告已生成: {report_url}")
                
            except Exception as e:
                print(f"报告生成失败: {e}")
                report_url = None
    
            # 更新审计日志中的报告链接
            if report_url:
                try:
                    import json
                    # 如果 details 是字符串，尝试解析为字典，否则新建
                    current_details = {}
                    if audit_log.details:
                        try:
                            current_details = json.loads(audit_log.details)
                        except:
                            current_details = {'raw': audit_log.details}
                    
                    current_details['report_url'] = report_url
                    audit_log.details = json.dumps(current_details)
                    db.session.commit()
                except Exception as e:
                    print(f"更新日志详情失败: {e}")
    
            # 清理临时文件
            try:
                os.remove(filepath)
                print(f"临时文件已清理: {filepath}")
            except:
                pass
    
            # 准备返回数据
            response_data = {
                'success': True,
                'result': result,
                'detection_tier': detection_tier,
                'user_role': user_role,
                'spectrogram': spectrogram,
                'report_url': report_url,
                'file_info': {
                    'filename': file.filename,
                    'hash': file_hash
                },
                'matched_identity': current_user.username if detection_tier == 'tier3' else None
            }
    
            return jsonify(response_data)

    except Exception as e:
        print(f"上传处理失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/user')
def api_user():
    """获取当前用户信息"""
    if current_user.is_authenticated:
        # 计算显示角色
        display_role = current_user.role
        if current_user.parent_id:
             display_role = 'member'
             
        return jsonify({
            'authenticated': True,
            'username': current_user.username,
            'role': current_user.role,
            'display_role': display_role, # member, user, vip, admin
            'is_vip': current_user.is_vip(),
            'is_admin': current_user.is_admin()
        })
    return jsonify({'authenticated': False})


# 初始化数据库
with app.app_context():
    init_db(app)


if __name__ == '__main__':
    print("=" * 50)
    print("语音伪造检测系统 v2.0")
    print("=" * 50)
    print("默认账户:")
    print("  普通用户: user / user123")
    print("  企业用户: vip / vip123")
    print("  管理员: admin / admin123")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
