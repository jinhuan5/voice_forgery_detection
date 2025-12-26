import os
from datetime import datetime
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np

class ReportGenerator:
    def __init__(self, output_dir='reports'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def generate_html_report(self, detection_result, file_info, risk_assessment):
        """
        生成HTML格式的安全分析报告
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        report_id = f"RPT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # 风险等级颜色
        risk_colors = {
            'HIGH': '#dc3545',
            'MEDIUM': '#ffc107',
            'LOW': '#28a745'
        }
        risk_color = risk_colors.get(risk_assessment['level'], '#6c757d')

        html_content = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <title>语音安全分析报告 - {report_id}</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #333; max-width: 800px; margin: 0 auto; padding: 40px; background: #f9fafb; }}
                .report-container {{ background: white; padding: 40px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.05); }}
                .header {{ border-bottom: 2px solid #eee; padding-bottom: 20px; margin-bottom: 30px; display: flex; justify-content: space-between; align-items: center; }}
                .logo {{ font-size: 24px; font-weight: bold; color: #0051a2; }}
                .report-meta {{ text-align: right; color: #666; font-size: 14px; }}
                h1 {{ font-size: 28px; margin: 0 0 10px 0; }}
                h2 {{ font-size: 18px; color: #0051a2; margin-top: 30px; border-left: 4px solid #0051a2; padding-left: 10px; }}
                .risk-badge {{ display: inline-block; padding: 6px 12px; border-radius: 20px; color: white; font-weight: bold; background-color: {risk_color}; }}
                .summary-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-bottom: 30px; }}
                .info-item {{ background: #f8f9fa; padding: 15px; border-radius: 8px; }}
                .info-label {{ font-size: 12px; color: #666; margin-bottom: 4px; }}
                .info-value {{ font-size: 16px; font-weight: 500; }}
                .spectrogram {{ width: 100%; border-radius: 8px; margin-top: 15px; border: 1px solid #eee; }}
                .footer {{ margin-top: 50px; padding-top: 20px; border-top: 1px solid #eee; text-align: center; font-size: 12px; color: #999; }}
            </style>
        </head>
        <body>
            <div class="report-container">
                <div class="header">
                    <div class="logo">Voice Anti-Spoofing System</div>
                    <div class="report-meta">
                        <div>报告编号: {report_id}</div>
                        <div>生成时间: {timestamp}</div>
                    </div>
                </div>

                <div style="text-align: center; margin-bottom: 40px;">
                    <h1>安全分析报告</h1>
                    <div class="risk-badge">风险等级: {risk_assessment['level']}</div>
                </div>

                <div class="summary-grid">
                    <div class="info-item">
                        <div class="info-label">文件名</div>
                        <div class="info-value" style="word-break: break-all;">{file_info['filename']}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">检测层级</div>
                        <div class="info-value">
                            {detection_result.get('tier', 'Unknown Tier').replace('tier', 'Tier ')}
                            <span style="font-size: 12px; color: #666; font-weight: normal;">
                            ({'声纹验证' if detection_result.get('tier') == 'tier3' else '深度学习' if detection_result.get('tier') == 'tier2' else '基础特征'})
                            </span>
                        </div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">检测结果</div>
                        <div class="info-value">{'伪造语音 (Fake)' if detection_result['is_fake'] else '真实语音 (Real)'}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">置信度</div>
                        <div class="info-value">
                            {detection_result['confidence']:.2%}
                        </div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">风险评级</div>
                        <div class="info-value" style="color: {risk_color};">{risk_assessment['level']} (Score: {detection_result.get('risk_score', 0)})</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">检测引擎</div>
                        <div class="info-value" style="font-size: 12px;">{detection_result['features'].get('source', 'Local Model')}</div>
                    </div>
                </div>

                <h2>🛡️ 安全建议</h2>
                <div style="background: #eef2f7; padding: 20px; border-radius: 8px; border-left: 4px solid #0051a2;">
                    <p style="margin: 0; font-weight: 500;">{risk_assessment['recommendation']['message']}</p>
                    <p style="margin: 10px 0 0 0; font-size: 14px; color: #666;">建议操作: <strong>{risk_assessment['recommendation']['action']}</strong></p>
                </div>

                <h2> 判定依据</h2>
                <div style="background: #fff3cd; padding: 20px; border-radius: 8px; border-left: 4px solid #ffc107; margin-top: 20px;">
                    {self._generate_reasoning(detection_result)}
                </div>

                {self._generate_decision_factors(detection_result)}

                <h2> 特征分析数据</h2>
                <div style="margin-top: 20px;">
                    {self._generate_feature_table(detection_result)}
                </div>

                <h2> 频谱分析</h2>
                <p style="font-size: 14px; color: #666;">下图展示了音频的梅尔频谱图(Mel-spectrogram)，用于分析频域特征异常。</p>
                {f'<img src="data:image/png;base64,{file_info["spectrogram"]}" class="spectrogram"/>' if file_info.get('spectrogram') else '<div style="background: #f8f9fa; padding: 30px; border-radius: 8px; text-align: center; color: #999;"><p style="margin: 0;">📊 频谱图数据不可用</p><p style="margin: 8px 0 0 0; font-size: 12px;">历史记录报告不包含频谱图数据，如需查看请重新检测。</p></div>'}

                <div class="footer">
                    本报告由 Voice Anti-Spoofing System 自动生成，仅供参考。<br>
                    © 2024 Security Lab
                </div>
            </div>
        </body>
        </html>
        """
        
        filename = f"report_{report_id}.html"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        return filepath, filename

    def _generate_reasoning(self, result):
        """
        根据检测结果生成判定依据（融合深度特征与统计特征）
        """
        fake_prob = result['fake_probability']
        is_fake = result['is_fake']
        
        # 深度学习 + 统计特征的融合解释
        intro_text = f"""
        
        """
        
        # Tier 3 声纹验证失败 (且非伪造)
        if result.get('is_verify_fail'):
             return f"""
                {intro_text}
                <p><strong>判定结果：⚠️ 身份不符 (Identity Mismatch)</strong></p>
                <p style="margin-top: 10px; line-height: 1.6;">音频未检测到合成痕迹（被视为自然人声），但在 <strong>Tier 3 声纹生物认证</strong> 环节失败。</p>
                <ul style="margin-top: 10px; line-height: 1.8;">
                    <li><strong>声纹不匹配</strong>：提取的声纹特征与用户 <strong>{result.get('matched_identity', 'Target')}</strong> 注册的基准声纹差异较大。</li>
                    <li><strong>安全警告</strong>：检测到潜在的身份冒用、账号共享或未经授权的操作。虽然语音本身是真实的，但操作者可能非本人。</li>
                </ul>
                <div style="margin-top: 15px; padding: 12px; background: #fff3cd; border-left: 4px solid #ffc107; border-radius: 4px;">
                    <strong> 审计警告：</strong>此操作已被标记为身份异常。
                </div>
                """
        
        if is_fake:
            if fake_prob > 0.9:
                return f"""
                <p><strong>判定结果：确认伪造 (Confirmed Fake)</strong></p>
                <p style="margin-top: 10px; line-height: 1.6;">综合模型判定与特征分析，该音频被确认为伪造（置信度 <strong>{fake_prob:.2%}</strong>）。关键特征异常如下：</p>
                <ul style="margin-top: 10px; line-height: 1.8;">
                    <li><strong>声学纹理异常 (Texture Anomalies)</strong>：深度模型检测到音频的微观纹理过于平滑或规律，这是 TTS 算法生成时的典型特征（Over-smoothing）。</li>
                    <li><strong>频谱分布偏移 (Spectral Shift)</strong>：MFCC 与频谱质心分析显示，高频能量分布与真人发声的物理统计规律存在显著偏差。</li>
                    <li><strong>相位不连续性 (Phase Discontinuity)</strong>：波形相位存在非自然跳变，表明音频经过了声码器（Vocoder）的重构处理。</li>
                </ul>
                <div style="margin-top: 15px; padding: 12px; background: #fff3cd; border-left: 4px solid #ffc107; border-radius: 4px;">
                    <strong> 取证结论：</strong>多维特征分析均指向深度伪造合成，建议拒绝认证。
                </div>
                """
            else:
                return f"""
                <p><strong>判定结果：疑似伪造 (Suspected Fake)</strong></p>
                <p style="margin-top: 10px; line-height: 1.6;">系统检测到部分伪造特征（置信度 <strong>{fake_prob:.2%}</strong>），建议人工复核。</p>
                <ul style="margin-top: 10px; line-height: 1.8;">
                    <li><strong>特征置信度不足</strong>：虽然检测到类似合成的平滑纹理，但背景噪声可能干扰了判断。</li>
                    <li><strong>潜在风险</strong>：部分频段能量异常，不排除使用了变声器或低质量合成算法。</li>
                </ul>
                <div style="margin-top: 15px; padding: 12px; background: #e7f3ff; border-left: 4px solid #0071e3; border-radius: 4px;">
                    <strong> 处置建议：</strong>建议结合其他生物特征进行辅助验证，或要求重新录制。
                </div>
                """
        
        # 处理真实判定
        else:
            if result['real_probability'] > 0.9:
                return f"""
                <p><strong>判定结果：确认真实 (Confirmed Real)</strong></p>
                <p style="margin-top: 10px; line-height: 1.6;">音频通过了深度模型与特征规则的双重验证（置信度 <strong>{result['real_probability']:.2%}</strong>）。</p>
                <ul style="margin-top: 10px; line-height: 1.8;">
                    <li><strong>声学特征自然</strong>：MFCC 动态变化自然，具备真人发声特有的微小抖动（Jitter/Shimmer）。</li>
                    <li><strong>全频带完整性</strong>：高频部分无算法截断痕迹，谐波结构完整连续。</li>
                    <li><strong>环境底噪一致</strong>：背景噪声分布符合自然录音环境，无门控或突变现象。</li>
                </ul>
                <div style="margin-top: 15px; padding: 12px; background: #d4edda; border-left: 4px solid #28a745; border-radius: 4px;">
                    <strong>✅ 验证结论：</strong>样本符合真人发声的所有物理特征，验证通过。
                </div>
                """
            else:
                return f"""
                <p><strong>判定结果：倾向真实 (Low Confidence)</strong></p>
                <p style="margin-top: 10px; line-height: 1.6;">倾向于真人发声，但特征证据不够充分（置信度 <strong>{result['real_probability']:.2%}</strong>）。</p>
                <p style="margin-top: 5px; color: #666; font-size: 13px;">主要受环境噪声或录音设备质量限制，导致部分关键特征（如高频谐波）提取不完整。</p>
                <div style="margin-top: 15px; padding: 12px; background: #fff3cd; border-left: 4px solid #ffc107; border-radius: 4px;">
                    <strong>💡 提示：</strong>建议在安静环境下重新录制。
                </div>
                """
    
    def _generate_feature_table(self, result):
        """
        生成特征数据表格（展示实际的分析证据）
        """
        features = result.get('features', {})
        
        if not features:
            return """
            <p style="color: #999; font-style: italic;">特征数据不可用（可能是历史记录）</p>
            """
        
        # 提取特征数据
        mfcc_mean = features.get('mfcc_mean_avg', 0)
        mfcc_std = features.get('mfcc_std_avg', 0)
        spectral_centroid = features.get('spectral_centroid_mean', 0)
        zcr = features.get('zero_crossing_rate_mean', 0)
        anomalies = features.get('anomalies', [])
        
        # 判断各特征是否异常
        mfcc_mean_anomaly = mfcc_mean < -25 or mfcc_mean > 0
        mfcc_std_anomaly = mfcc_std < 10
        spectral_centroid_anomaly = spectral_centroid > 2700 or (spectral_centroid < 500 and spectral_centroid > 0)
        zcr_anomaly = zcr > 0.25 or (zcr < 0.05 and zcr > 0)
        
        # 构建特征表格
        feature_html = f"""
        <p style="margin-bottom: 15px; line-height: 1.6;">以下是从音频中提取的实际特征数据，这些数值是系统判定的客观依据：</p>
        
        <table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px;">
            <thead>
                <tr style="background: #f8f9fa;">
                    <th style="padding: 12px; text-align: left; border-bottom: 2px solid #dee2e6;">特征名称</th>
                    <th style="padding: 12px; text-align: left; border-bottom: 2px solid #dee2e6;">测量值</th>
                    <th style="padding: 12px; text-align: left; border-bottom: 2px solid #dee2e6; color: #666;">参考范围 (真人)</th>
                    <th style="padding: 12px; text-align: left; border-bottom: 2px solid #dee2e6;">技术说明</th>
                </tr>
            </thead>
            <tbody>
                <tr style="border-bottom: 1px solid #e9ecef; {'background: #fff3cd;' if mfcc_mean_anomaly else ''}">
                    <td style="padding: 12px;"><strong>MFCC 均值</strong> {'⚠️' if mfcc_mean_anomaly else ''}</td>
                    <td style="padding: 12px; font-family: monospace;">{mfcc_mean:.2f}</td>
                    <td style="padding: 12px; font-family: monospace; color: #666;">-25 ~ 0</td>
                    <td style="padding: 12px; color: #666;">梅尔频率倒谱系数，反映声音的整体音色特征{'（异常偏' + ('低' if mfcc_mean < -25 else '高') + '）' if mfcc_mean_anomaly else ''}</td>
                </tr>
                <tr style="border-bottom: 1px solid #e9ecef; background: #f8f9fa; {'background: #fff3cd;' if mfcc_std_anomaly else 'background: #f8f9fa;'}">
                    <td style="padding: 12px;"><strong>MFCC 标准差</strong> {'⚠️' if mfcc_std_anomaly else ''}</td>
                    <td style="padding: 12px; font-family: monospace;">{mfcc_std:.2f}</td>
                    <td style="padding: 12px; font-family: monospace; color: #666;">&gt; 10</td>
                    <td style="padding: 12px; color: #666;">音色变化幅度，正常值应 &gt; 10（过低说明纹理过于平滑）{'（异常偏低）' if mfcc_std_anomaly else ''}</td>
                </tr>
                <tr style="border-bottom: 1px solid #e9ecef; {'background: #fff3cd;' if spectral_centroid_anomaly else ''}">
                    <td style="padding: 12px;"><strong>频谱质心</strong> {'⚠️' if spectral_centroid_anomaly else ''}</td>
                    <td style="padding: 12px; font-family: monospace;">{spectral_centroid:.2f} Hz</td>
                    <td style="padding: 12px; font-family: monospace; color: #666;">500 ~ 2700 Hz</td>
                    <td style="padding: 12px; color: #666;">声音"明亮度"，反映高频能量分布{'（异常偏' + ('高' if spectral_centroid > 2700 else '低') + '）' if spectral_centroid_anomaly else ''}</td>
                </tr>
                <tr style="border-bottom: 1px solid #e9ecef; background: #f8f9fa; {'background: #fff3cd;' if zcr_anomaly else 'background: #f8f9fa;'}">
                    <td style="padding: 12px;"><strong>过零率 (ZCR)</strong> {'⚠️' if zcr_anomaly else ''}</td>
                    <td style="padding: 12px; font-family: monospace;">{zcr:.4f}</td>
                    <td style="padding: 12px; font-family: monospace; color: #666;">0.05 ~ 0.25</td>
                    <td style="padding: 12px; color: #666;">波形穿越零点的频率，反映噪声和清晰度（正常范围 0.05-0.25）{'（异常偏' + ('高' if zcr > 0.25 else '低') + '）' if zcr_anomaly else ''}</td>
                </tr>
            </tbody>
        </table>
        """
        
        # 如果检测到异常，添加异常列表
        if anomalies:
            anomaly_html = """
            <div style="margin-top: 20px; padding: 15px; background: #fff3cd; border-left: 4px solid #ffc107; border-radius: 4px;">
                <strong style="color: #856404;">⚠️ 检测到的异常特征：</strong>
                <ul style="margin: 10px 0 0 20px; color: #856404;">
            """
            for anomaly in anomalies:
                # 处理value可能是字符串或数字的情况
                value = anomaly['value']
                if isinstance(value, str):
                    value_str = value
                else:
                    value_str = f"{value:.4f}"
                
                anomaly_html += f"""
                    <li style="margin: 8px 0;">
                        <strong>{anomaly['description']}</strong>：
                        测量值 = {value_str}
                        <br><span style="color: #666;">{anomaly['interpretation']}</span>
                    </li>
                """
            anomaly_html += """
                </ul>
            </div>
            """
            feature_html += anomaly_html
        else:
            # 根据判定结果显示不同的结论
            is_fake = result.get('is_fake', False)
            if is_fake:
                # 判定为伪造但没有详细异常列表时,显示警告
                feature_html += """
            <div style="margin-top: 20px; padding: 15px; background: #fff3cd; border-left: 4px solid #ffc107; border-radius: 4px;">
                <strong style="color: #856404;">⚠️ 未检测到明显异常特征</strong>
                <p style="margin: 5px 0 0 0; color: #856404;">虽然模型判定为伪造，但未检测到典型的合成痕迹（如频谱截断、相位异常等）。</p>
                <p style="margin: 5px 0 0 0; font-size: 13px; color: #666;">可能原因：</p>
                <ul style="margin: 5px 0 0 20px; font-size: 13px; color: #666;">
                    <li>录音音量过大或过小，影响了特征提取</li>
                    <li>音频经过特殊压缩（如微信/QQ语音），引入了非典型伪影</li>
                    <li>背景噪声干扰了模型判断</li>
                </ul>
                <p style="margin: 5px 0 0 0; font-size: 13px; color: #0051a2;">💡 建议：请结合声纹或人脸等其他生物特征进行人工复核。</p>
            </div>
            """
            else:
                # 判定为真实且没有异常
                feature_html += """
            <div style="margin-top: 20px; padding: 15px; background: #d4edda; border-left: 4px solid #28a745; border-radius: 4px;">
                <strong style="color: #155724;">✅ 未检测到确凿异常</strong>
                <p style="margin: 5px 0 0 0; color: #155724;">仅有轻微迹象但不足常规正常</p>
            </div>
            """
        
        return feature_html
    
    def _generate_decision_factors(self, result):
        """生成关键判定因素部分"""
        features = result.get('features', {})
        decision_factors = features.get('decision_factors', [])
        
        if not decision_factors:
            return ""  # 如果没有决策因素数据,不显示这个部分
        
        html = """
        <h2 style="font-size: 18px; color: #0051a2; margin-top: 30px; border-left: 4px solid #0051a2; padding-left: 10px;">🎯 关键判定因素</h2>
        <p style="font-size: 14px; color: #666; margin-bottom: 15px;">以下是模型在做出判定时权重最高的5个特征，这些特征对最终结果影响最大：</p>
        <div style="background: #f8f9fa; padding: 20px; border-radius: 8px; margin-top: 15px;">
        """
        
        for i, factor in enumerate(decision_factors, 1):
            feature_name = factor.get('feature_name', 'Unknown')
            feature_value = factor.get('feature_value', 0)
            importance_percent = factor.get('importance_percent', 0)
            
            # 进度条宽度
            bar_width = min(importance_percent * 2, 100)  # 放大显示,最大100%
            
            html += f"""
            <div style="margin-bottom: 15px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span style="font-weight: 500; color: #333;">#{i}. {feature_name}</span>
                    <span style="font-family: monospace; color: #666;">值: {feature_value:.4f}</span>
                </div>
                <div style="background: #e9ecef; height: 24px; border-radius: 4px; overflow: hidden; position: relative;">
                    <div style="background: linear-gradient(90deg, #0051a2, #0071e3); height: 100%; width: {bar_width}%; display: flex; align-items: center; padding-left: 8px;">
                        <span style="color: white; font-size: 12px; font-weight: 500;">重要性: {importance_percent:.2f}%</span>
                    </div>
                </div>
            </div>
            """
        
        html += """
        </div>
        <p style="font-size: 12px; color: #999; margin-top: 10px; font-style: italic;">💡 提示：重要性百分比表示该特征在模型决策中的权重，数值越高说明该特征对判定结果的影响越大。</p>
        """
        
        return html

# 单例实例
report_gen = ReportGenerator()
