#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
声纹管理路由蓝图
处理声纹注册、删除和查询
"""

import os
import os
from flask import Blueprint, render_template, request, jsonify, flash, redirect, url_for, current_app
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from models import db, VoicePrint
from speaker_verification import get_verifier
from datetime import datetime

voiceprint_bp = Blueprint('voiceprint', __name__, url_prefix='/voiceprint')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'wav', 'mp3', 'm4a', 'flac', 'ogg'}

@voiceprint_bp.route('/')
@login_required
def index():
    """声纹管理页面"""
    # 允许所有 VIP 用户（含企业成员）访问
    if not current_user.is_vip():
        flash('只有企业版用户可以使用声纹管理功能', 'error')
        return redirect(url_for('index'))
        
    voiceprint = VoicePrint.query.filter_by(user_id=current_user.id).first()
    return render_template('voiceprint.html', voiceprint=voiceprint)

@voiceprint_bp.route('/register', methods=['POST'])
@login_required
def register():
    """注册/更新声纹"""
    if not current_user.is_vip():
        return jsonify({'error': '无权操作'}), 403
        
    if 'file' not in request.files:
        flash('没有选择文件', 'error')
        return redirect(url_for('voiceprint.index'))
    
    file = request.files['file']
    if file.filename == '':
        flash('没有选择文件', 'error')
        return redirect(url_for('voiceprint.index'))
    
    if not allowed_file(file.filename):
        flash('不支持的文件类型', 'error')
        return redirect(url_for('voiceprint.index'))
    
    try:
        # 保存临时文件
        safe_filename = secure_filename(file.filename)
        filename = f"vp_{current_user.id}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{safe_filename}"
        filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # 提取声纹
        verifier = get_verifier()
        embedding = verifier.extract_embedding(filepath)
        
        if embedding is None:
            flash('声纹提取失败，请尝试更清晰的音频', 'error')
        else:
            # 序列化
            embedding_bytes = verifier.embedding_to_bytes(embedding)
            
            # 保存到数据库
            vp = VoicePrint.query.filter_by(user_id=current_user.id).first()
            if vp:
                vp.embedding = embedding_bytes
                vp.sample_filename = file.filename
                vp.updated_at = datetime.utcnow()
                flash('声纹已更新', 'success')
            else:
                vp = VoicePrint(
                    user_id=current_user.id,
                    embedding=embedding_bytes,
                    sample_filename=file.filename
                )
                db.session.add(vp)
                flash('声纹注册成功', 'success')
            
            db.session.commit()
            
        # 清理文件
        os.remove(filepath)
        
    except Exception as e:
        flash(f'注册失败: {str(e)}', 'error')
        print(f"Voiceprint register failed: {e}")
        
    return redirect(url_for('voiceprint.index'))

@voiceprint_bp.route('/delete', methods=['POST'])
@login_required
def delete():
    """删除声纹"""
    vp = VoicePrint.query.filter_by(user_id=current_user.id).first()
    if vp:
        db.session.delete(vp)
        db.session.commit()
        flash('声纹已删除', 'success')
    else:
        flash('未找到声纹记录', 'error')
    
    return redirect(url_for('voiceprint.index'))
