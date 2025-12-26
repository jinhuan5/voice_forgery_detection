#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库模型定义
User: 用户表
AuditLog: 审计日志表
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """用户模型"""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), default='user')  # user, vip, admin
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # 企业版子账号关联
    parent_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    children = db.relationship('User', backref=db.backref('parent', remote_side=[id]))
    
    # 关联审计日志
    audit_logs = db.relationship('AuditLog', backref='user', lazy='dynamic')
    
    def set_password(self, password):
        """设置密码哈希"""
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        """验证密码"""
        return check_password_hash(self.password_hash, password)
    
    def is_admin(self):
        return self.role == 'admin'
    
    def is_vip(self):
        """是否享有企业版权益 (自身是VIP/Admin 或 是企业子账号)"""
        if self.role in ['vip', 'admin']:
            return True
        # 检查是否为企业子账号
        if self.parent_id and self.parent and self.parent.role in ['vip', 'admin']:
            return True
        return False
        
    def can_manage_team(self):
        """是否可以管理团队 (仅限 企业管理员)"""
        return self.role in ['vip', 'admin']
    
    def __repr__(self):
        return f'<User {self.username}>'


class AuditLog(db.Model):
    """审计日志模型"""
    __tablename__ = 'audit_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    action = db.Column(db.String(50), nullable=False)  # upload, login, logout, etc.
    filename = db.Column(db.String(255), nullable=True)
    result = db.Column(db.String(50), nullable=True)  # real, fake, error
    confidence = db.Column(db.Float, nullable=True)
    detection_tier = db.Column(db.String(20), nullable=True)  # tier1, tier2
    ip_address = db.Column(db.String(45), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    details = db.Column(db.Text, nullable=True)  # JSON 格式的详细信息
    
    def __repr__(self):
        return f'<AuditLog {self.action} by User {self.user_id}>'


class VoicePrint(db.Model):
    """声纹数据模型 - 存储用户声纹基准"""
    __tablename__ = 'voice_prints'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    embedding = db.Column(db.LargeBinary, nullable=False)  # 序列化的声纹向量
    sample_filename = db.Column(db.String(255), nullable=True)  # 原始样本文件名
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # 关联用户
    user = db.relationship('User', backref=db.backref('voiceprint', uselist=False))
    
    def __repr__(self):
        return f'<VoicePrint for User {self.user_id}>'


def init_db(app):
    """初始化数据库并创建默认用户"""
    with app.app_context():
        db.create_all()
        
        # 检查是否存在管理员
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', role='admin')
            admin.set_password('admin123')
            db.session.add(admin)
            print("[DB] Created admin user: admin/admin123")
        
        # 创建演示用户
        if not User.query.filter_by(username='user').first():
            user = User(username='user', role='user')
            user.set_password('user123')
            db.session.add(user)
            print("[DB] Created demo user: user/user123")
        
        if not User.query.filter_by(username='vip').first():
            vip = User(username='vip', role='vip')
            vip.set_password('vip123')
            db.session.add(vip)
            print("[DB] Created VIP user: vip/vip123")
        
        db.session.commit()
