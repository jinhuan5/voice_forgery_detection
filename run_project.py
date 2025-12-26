#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
启动语音伪造检测 Web 应用 v2.0
支持用户认证、分级检测、后台管理
"""

import os
import sys
import subprocess
from datetime import datetime

def main():
    """主函数"""
    print("=" * 50)
    print(" 语音伪造检测系统 v2.0")
    print("=" * 50)
    print(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 检查模型文件 (Wav2Vec2 微调后的模型)
    model_path = 'models/best_model.pt'
    
    if os.path.exists(model_path):
        print(f"[OK] 深度学习模型: {model_path}")
    else:
        print(f"[WARN] 模型文件不存在: {model_path}")
        print("       企业用户将无法使用深度学习检测 (Tier 2)")
        print("       请先运行: python train_model.py")
    
    # 切换到webapp目录
    if not os.path.exists('webapp'):
        print("[ERROR] webapp目录不存在")
        return False
    
    print("\n" + "-" * 50)
    print("演示账户:")
    print("  普通用户: user / user123  (MFCC检测)")
    print("  企业用户: vip / vip123    (深度学习检测)")
    print("  管理员:   admin / admin123 (完整权限)")
    print("-" * 50)
    print("\n启动 Web 应用...")
    print("访问地址: http://localhost:5000")
    print("管理后台: http://localhost:5000/admin/dashboard (需管理员登录)")
    print("\n按 Ctrl+C 停止应用\n")
    
    try:
        # 切换到webapp目录并启动应用
        os.chdir('webapp')
        subprocess.run([sys.executable, 'app_new.py'])
        
    except KeyboardInterrupt:
        print("\n\n应用已停止")
    except Exception as e:
        print(f"\n启动Web应用失败: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n系统启动失败")
        sys.exit(1)


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
启动使用清理后数据的Web应用
"""

import os
import sys
import subprocess
from datetime import datetime

def main():
    """主函数"""
    print(" 启动语音伪造检测Web应用")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 检查模型文件
    model_files = [
        'models/detector.pkl',
        'models/scaler.pkl'
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f" {model_file} 存在")
        else:
            print(f" {model_file} 不存在")
            print("请先运行: python train_model.py")
            return False
    
    # 切换到webapp目录
    if not os.path.exists('webapp'):
        print(" webapp目录不存在")
        return False
    
    print("\n启动Web应用...")
    print("访问地址: http://localhost:5000")
    print("健康检查: http://localhost:5000/health")
    print("\n按 Ctrl+C 停止应用")
    
    try:
        # 切换到webapp目录并启动应用
        os.chdir('webapp')
        subprocess.run([sys.executable, 'app.py'])
        
    except KeyboardInterrupt:
        print("\n\n应用已停止")
    except Exception as e:
        print(f"\n启动Web应用失败: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n ")
    else:
        print("\n 系统启动失败")
        sys.exit(1)
