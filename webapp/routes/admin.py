#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
管理员路由蓝图
处理后台管理功能
"""

from flask import Blueprint, render_template, request, jsonify, redirect, url_for, flash
from flask_login import login_required, current_user
from functools import wraps
from models import db, User, AuditLog
from sqlalchemy import or_
from datetime import datetime

admin_bp = Blueprint('admin', __name__, url_prefix='/admin')


def admin_required(f):
    """管理员权限装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin():
            flash('需要管理员权限', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function


@admin_bp.route('/dashboard')
@login_required
@admin_required
def dashboard():
    """管理员仪表盘"""
    # 统计数据
    total_users = User.query.count()
    total_detections = AuditLog.query.filter_by(action='detection').count()
    fake_detections = AuditLog.query.filter_by(action='detection', result='fake').count()
    suspicious_detections = AuditLog.query.filter_by(action='detection', result='suspicious').count()
    real_detections = AuditLog.query.filter_by(action='detection', result='real').count()
    
    # 最近日志
    recent_logs = AuditLog.query.order_by(AuditLog.timestamp.desc()).limit(20).all()
    
    stats = {
        'total_users': total_users,
        'total_detections': total_detections,
        'fake_detections': fake_detections,
        'suspicious_detections': suspicious_detections,
        'real_detections': real_detections,
        'fake_rate': round(fake_detections / total_detections * 100, 1) if total_detections > 0 else 0
    }
    
    return render_template('admin/dashboard.html', stats=stats, logs=recent_logs)


@admin_bp.route('/users')
@login_required
@admin_required
def users():
    """用户管理"""
    all_users = User.query.order_by(User.created_at.desc()).all()
    return render_template('admin/users.html', users=all_users)


@admin_bp.route('/users/<int:user_id>/role', methods=['POST'])
@login_required
@admin_required
def update_role(user_id):
    """更新用户角色"""
    user = User.query.get_or_404(user_id)
    new_role = request.form.get('role')
    
    if new_role in ['user', 'vip', 'admin']:
        user.role = new_role
        # 记录审计日志
        log = AuditLog(
            user_id=current_user.id,
            action='update_role',
            result='success',
            details=f"Updated user {user.username} (ID: {user.id}) role to {new_role}",
            ip_address=request.remote_addr
        )
        db.session.add(log)
        
        db.session.commit()
        # flash(f'已将 {user.username} 的角色更新为 {new_role}', 'success') # 已由审计日志替代
    else:
        flash('无效的角色', 'error')
    
    return redirect(url_for('admin.users'))


@admin_bp.route('/logs')
@login_required
@admin_required
def logs():
    """审计日志"""
    page = request.args.get('page', 1, type=int)
    per_page = 50
    
    query = AuditLog.query.order_by(AuditLog.timestamp.desc())
    
    # 获取筛选参数
    action_filter = request.args.get('action')
    result_filter = request.args.get('result')
    username_filter = request.args.get('username')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    keyword = request.args.get('keyword')

    # 应用筛选条件
    if action_filter and action_filter != 'all':
        query = query.filter_by(action=action_filter)
        
    if result_filter and result_filter != 'all':
        query = query.filter_by(result=result_filter)
        
    if username_filter:
        query = query.join(User).filter(User.username.like(f'%{username_filter}%'))
        
    if start_date:
        try:
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            query = query.filter(AuditLog.timestamp >= start_dt)
        except ValueError:
            pass
            
    if end_date:
        try:
            # 加一天以包含结束日期当天
            end_dt = datetime.strptime(end_date, '%Y-%m-%d').replace(hour=23, minute=59, second=59)
            query = query.filter(AuditLog.timestamp <= end_dt)
        except ValueError:
            pass
            
    if keyword:
        # 搜索文件名或详细信息
        search = f'%{keyword}%'
        query = query.filter(or_(
            AuditLog.filename.like(search),
            AuditLog.details.like(search),
            AuditLog.ip_address.like(search)
        ))
    
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    
    return render_template('admin/logs.html', logs=pagination.items, pagination=pagination)


@admin_bp.route('/api/stats')
@login_required
@admin_required
def api_stats():
    """统计数据 API"""
    from datetime import datetime, timedelta
    
    # 最近7天的检测趋势
    days = []
    for i in range(6, -1, -1):
        date = datetime.utcnow().date() - timedelta(days=i)
        count = AuditLog.query.filter(
            AuditLog.action == 'detection',
            db.func.date(AuditLog.timestamp) == date
        ).count()
        days.append({'date': date.strftime('%m/%d'), 'count': count})
        
    # 结果分布
    distribution = {
        'fake': AuditLog.query.filter_by(action='detection', result='fake').count(),
        'suspicious': AuditLog.query.filter_by(action='detection', result='suspicious').count(),
        'real': AuditLog.query.filter_by(action='detection', result='real').count()
    }
    
    return jsonify({'trend': days, 'distribution': distribution})
