from flask import Blueprint, render_template, request, jsonify, current_app, redirect, url_for
from flask_login import login_required, current_user
from models import AuditLog, db
from sqlalchemy import desc

platform_bp = Blueprint('platform', __name__, url_prefix='/platform')

@platform_bp.route('/dashboard')
@login_required
def dashboard():
    """企业控制台仪表盘"""
    # 限制：成员无法查看仪表盘，直接跳转到工作台
    if current_user.parent_id and not current_user.can_manage_team():
        return redirect(url_for('platform.workspace'))

    # 获取团队成员列表 (供筛选使用)
    team_members = current_user.children
    
    # 确定查询范围
    # 默认查看自己和所有子账号
    team_user_ids = [current_user.id] + [u.id for u in team_members]
    
    # 处理筛选
    selected_member_id = request.args.get('member_id', type=int)
    selected_result_type = request.args.get('result_type', type=str)
    
    query = AuditLog.query.filter(AuditLog.action == 'detection')
    
    # 成员筛选
    if selected_member_id:
        if selected_member_id in team_user_ids:
            query = query.filter(AuditLog.user_id == selected_member_id)
        else:
            query = query.filter(AuditLog.user_id.in_(team_user_ids))
    else:
        query = query.filter(AuditLog.user_id.in_(team_user_ids))
        
    # 结果类型筛选
    if selected_result_type in ['fake', 'real', 'suspicious']:
        query = query.filter(AuditLog.result == selected_result_type)

    # 获取统计数据 (基于筛选结果)
    total_scans = query.count()
    fake_detected = query.filter(AuditLog.result == 'fake').count()
    
    # 获取最近记录 (基于筛选结果)
    recent_logs = query.order_by(desc(AuditLog.timestamp)).limit(20).all()
        
    return render_template('platform/dashboard.html', 
                         total_scans=total_scans,
                         fake_detected=fake_detected,
                         recent_logs=recent_logs,
                         team_members=team_members,
                         selected_member_id=selected_member_id,
                         selected_result_type=selected_result_type)

@platform_bp.route('/workspace')
@login_required
def workspace():
    """专业检测工作台"""
    return render_template('platform/workspace.html')

@platform_bp.route('/members')
@login_required
def members():
    """成员管理页面"""
    if not current_user.can_manage_team():
        return render_template('platform/error.html', message="无权访问"), 403
        
    team_members = current_user.children
    return render_template('platform/members.html', members=team_members)

@platform_bp.route('/members/add', methods=['POST'])
@login_required
def add_member():
    """添加成员"""
    if not current_user.can_manage_team():
        return jsonify({'error': '无权操作'}), 403
        
    username = request.form.get('username')
    password = request.form.get('password')
    
    if not username or not password:
        return jsonify({'error': '请填写完整信息'}), 400
        
    from models import User # Import here to avoid circular
    if User.query.filter_by(username=username).first():
        return jsonify({'error': '用户名已存在'}), 400
        
    new_member = User(username=username, role='user', parent_id=current_user.id)
    new_member.set_password(password)
    db.session.add(new_member)
    db.session.commit()
    
    return jsonify({'success': True, 'message': '成员添加成功'})

@platform_bp.route('/members/delete/<int:user_id>', methods=['POST'])
@login_required
def delete_member(user_id):
    """删除成员"""
    if not current_user.can_manage_team():
        return jsonify({'error': '无权操作'}), 403
        
    from models import User
    member = User.query.get_or_404(user_id)
    
    # Check permission
    if member.parent_id != current_user.id:
        return jsonify({'error': '无法删除非本团队成员'}), 403
        
    db.session.delete(member)
    db.session.commit()
    
    return jsonify({'success': True, 'message': '成员已移除'})

@platform_bp.route('/voiceprints')
@login_required
def voiceprints():
    """企业声纹管理 (仅管理员)"""
    if not current_user.can_manage_team():
        return redirect(url_for('platform.workspace'))
        
    # 获取所有成员 (包括自己)
    team = [current_user] + current_user.children
    
    # 获取声纹状态
    from models import VoicePrint
    voiceprint_map = {vp.user_id: vp for vp in VoicePrint.query.filter(VoicePrint.user_id.in_([u.id for u in team])).all()}
    
    team_data = []
    for u in team:
        team_data.append({
            'user': u,
            'voiceprint': voiceprint_map.get(u.id)
        })
        
    return render_template('platform/voiceprints.html', team_data=team_data)

@platform_bp.route('/voiceprints/delete/<int:user_id>', methods=['POST'])
@login_required
def delete_voiceprint(user_id):
    """管理员删除成员声纹"""
    if not current_user.can_manage_team():
        return jsonify({'error': '无权操作'}), 403
        
    from models import User, VoicePrint
    target_user = User.query.get_or_404(user_id)
    
    # 验证权限: 只能删除自己或子账号的声纹
    if target_user.id != current_user.id and target_user.parent_id != current_user.id:
        return jsonify({'error': '无权操作此用户'}), 403
        
    vp = VoicePrint.query.filter_by(user_id=user_id).first()
    if vp:
        db.session.delete(vp)
        db.session.commit()
        return jsonify({'success': True, 'message': '声纹已删除'})
    return jsonify({'error': '声纹不存在'}), 404
