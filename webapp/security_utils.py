import hashlib
import logging
import os
from datetime import datetime

# 配置安全日志
def setup_security_logging(log_dir='logs'):
    """配置安全审计日志"""
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f'security_audit_{datetime.now().strftime("%Y%m")}.log')
    
    # 创建logger
    logger = logging.getLogger('security_audit')
    logger.setLevel(logging.INFO)
    
    # 防止重复添加handler
    if not logger.handlers:
        # 文件处理器
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        formatter = logging.Formatter('%(asctime)s - [SECURITY] - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# 获取logger实例
security_logger = setup_security_logging()

def calculate_file_hash(filepath, algorithm='sha256'):
    """
    计算文件的哈希值，用于完整性校验
    
    参数:
    - filepath: 文件路径
    - algorithm: 哈希算法 (默认sha256)
    
    返回:
    - hexdigest: 哈希值的十六进制字符串
    """
    try:
        hash_obj = hashlib.new(algorithm)
        with open(filepath, 'rb') as f:
            # 分块读取，防止大文件占用过多内存
            for chunk in iter(lambda: f.read(4096), b""):
                hash_obj.update(chunk)
        return hash_obj.hexdigest()
    except Exception as e:
        security_logger.error(f"Hash calculation failed for {filepath}: {e}")
        return None

def log_security_event(event_type, details, status="SUCCESS"):
    """
    记录安全事件
    
    参数:
    - event_type: 事件类型 (e.g., 'FILE_UPLOAD', 'DETECTION', 'SYSTEM_START')
    - details: 事件详情字典
    - status: 状态 (SUCCESS/FAILURE/WARNING)
    """
    msg = f"Type: {event_type} | Status: {status} | Details: {details}"
    if status == "FAILURE":
        security_logger.warning(msg)
    else:
        security_logger.info(msg)
    
    # 如果是检测完成事件，保存到JSON
    if event_type == 'DETECTION_COMPLETE':
        save_to_audit_json(details)

def save_to_audit_json(details):
    """
    将检测结果保存到 JSON 文件以供前端查询
    """
    import json
    audit_file = 'security_audit.json'
    
    # 读取现有数据
    try:
        if os.path.exists(audit_file):
            with open(audit_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            data = []
    except:
        data = []
    
    # 添加新记录（保留最近100条）
    data.insert(0, details)
    data = data[:100]
    
    # 保存
    with open(audit_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def assess_risk_level(fake_probability):
    """
    根据伪造概率评估风险等级
    
    参数:
    - fake_probability: 伪造语音的概率 (0-1)
    
    返回:
    - risk_level: 风险等级 ('LOW', 'MEDIUM', 'HIGH')
    """
    if fake_probability >= 0.8:
        return 'HIGH'
    elif fake_probability >= 0.5:
        return 'MEDIUM'
    else:
        return 'LOW'

def generate_security_recommendation(risk_level, is_fake):
    """
    根据风险等级生成安全建议
    
    参数:
    - risk_level: 风险等级
    - is_fake: 是否为伪造
    
    返回:
    - recommendation: 安全建议字典
    """
    recommendations = {
        'HIGH': {
            'action': '拒绝认证',
            'message': '检测到高风险伪造攻击！建议立即拒绝访问并记录此次尝试。',
            'color': 'danger',
            'icon': '🚨'
        },
        'MEDIUM': {
            'action': '人工审核',
            'message': '检测到中等风险，建议进行二次验证或人工审核。',
            'color': 'warning',
            'icon': '⚠️'
        },
        'LOW': {
            'action': '通过认证' if not is_fake else '继续监控',
            'message': '风险较低，可以通过认证。' if not is_fake else '虽然风险较低，但仍建议保持警惕。',
            'color': 'success',
            'icon': '✅'
        }
    }
    return recommendations.get(risk_level, recommendations['MEDIUM'])

