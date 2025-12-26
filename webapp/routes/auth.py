#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
认证路由蓝图
处理登录、注册、登出
"""

from flask import Blueprint, render_template, redirect, url_for, request, flash
from flask_login import login_user, logout_user, login_required, current_user
from flask_login import login_user, logout_user, login_required, current_user
from models import db, User, AuditLog
import re

auth_bp = Blueprint('auth', __name__)


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """用户登录"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember', False)
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user, remember=remember)
            
            # 记录登录日志
            log = AuditLog(
                user_id=user.id,
                action='login',
                ip_address=request.remote_addr
            )
            db.session.add(log)
            db.session.commit()
            
            # 根据用户角色跳转
            next_page = request.args.get('next')
            
            # 如果有 next 且不是首页，则跳转到 next
            if next_page and next_page != '/' and next_page != url_for('index'):
                return redirect(next_page)
            
            # 管理员跳转到后台
            if user.is_admin():
                return redirect(url_for('admin.dashboard'))
                
            # 企业用户 (VIP 或 企业子账号) 跳转到企业面板
            if user.is_vip():
                return redirect(url_for('platform.dashboard'))
            
            # 普通用户跳转到主页
            if next_page:
                return redirect(next_page)
            return redirect(url_for('index'))
        else:
            flash('用户名或密码错误', 'error')
    
    return render_template('login.html')


@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    """用户注册"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm', '')
        
        # 验证
        if not username or not password:
            flash('请填写所有字段', 'error')
        elif len(username) < 3:
            flash('用户名至少3个字符', 'error')
        elif len(password) < 8:
            flash('密码长度至少需要8位', 'error')
        elif not re.search(r"[a-z]", password) or not re.search(r"[A-Z]", password) or not re.search(r"[0-9]", password):
            flash('密码必须包含大小写字母和数字', 'error')
        elif password != confirm:
            flash('两次密码不一致', 'error')
        elif User.query.filter_by(username=username).first():
            flash('用户名已存在', 'error')
        else:
            # 创建用户 (默认普通用户)
            user = User(username=username, role='user')
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            
            flash('注册成功，请登录', 'success')
            return redirect(url_for('auth.login'))
    
    return render_template('register.html')


@auth_bp.route('/logout')
@login_required
def logout():
    """用户登出"""
    # 记录登出日志
    log = AuditLog(
        user_id=current_user.id,
        action='logout',
        ip_address=request.remote_addr
    )
    db.session.add(log)
    db.session.commit()
    
    logout_user()
    flash('已成功登出', 'success')
    return redirect(url_for('auth.login'))
