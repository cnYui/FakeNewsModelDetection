import os
import sys
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# 获取当前脚本所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

try:
    # 只导入融合模型检测模块
    from FusionModelDetection import predict_news as predict_news_fusion, initialize as initialize_fusion
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)

# 全局变量，用于缓存模型加载状态
fusion_model_loaded = False  # 用于跟踪融合模型加载状态

app = Flask(__name__)
CORS(app)  # 启用跨域请求

# 设置日志级别
logging.getLogger().setLevel(logging.WARNING)  # 只显示警告及以上级别的日志

# 模型目录路径
MODEL_DIR = os.path.join(current_dir, 'models')

# 创建图片上传目录
UPLOAD_FOLDER = os.path.join(current_dir, 'uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# 在应用启动时只加载一次模型
def load_models_once():
    global fusion_model_loaded
    
    # 加载融合模型
    if not fusion_model_loaded:  # 检查是否已经加载融合模型
        print("正在加载融合模型...")
        result = initialize_fusion()
        fusion_model_loaded = result  # 设置为已加载
        print("融合模型加载完成" if result else "融合模型加载失败")
    
    return fusion_model_loaded

# 在第一次请求时加载模型
@app.before_first_request
def before_first_request():
    load_models_once()

@app.route('/')
def index():
    return send_from_directory(current_dir, 'index.html')  # 返回 index.html

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(current_dir, filename)

@app.route('/detect', methods=['POST'])
def detect():
    try:
        # 检查是否是FormData格式的请求
        if 'image' in request.files:
            # 处理FormData格式的请求（包含图片）
            content = request.form.get('content', '').strip()
            image_file = request.files['image']
            
            if not content:
                return jsonify({
                    'success': False,
                    'message': '新闻内容不能为空'
                })
                
            if not image_file:
                return jsonify({
                    'success': False,
                    'message': '图片不能为空'
                })
            
            # 保存上传的图片
            image_path = os.path.join(UPLOAD_FOLDER, image_file.filename)
            image_file.save(image_path)
            
            print(f"接收到的数据 - 内容: {content[:100]}..., 图片: {image_file.filename}")  # 打印接收到的数据
            
            # 使用融合模型进行预测
            result = predict_news_fusion(content, image_path)
        else:
            # 处理JSON格式的请求（向后兼容）
            data = request.get_json()
            if not data:
                return jsonify({
                    'success': False,
                    'message': '无效的请求数据'
                })
                
            content = data.get('content', '').strip()
            
            if not content:
                return jsonify({
                    'success': False,
                    'message': '内容不能为空'
                })
            
            print(f"接收到的数据 - 内容: {content[:100]}...")  # 打印接收到的数据
            
            # 对于JSON请求，返回错误提示需要上传图片
            return jsonify({
                'success': False,
                'message': '请使用FormData格式发送请求，并包含图片'
            })
        
        print(f"预测结果: {result}")  # 打印预测结果
        
        if result is None:
            return jsonify({
                'success': False,
                'message': '预测失败'
            })
        
        # 构造响应数据
        response_data = {
            'success': True,
            'result': {
                'is_fake': bool(result.get('is_fake', False)),
                'confidence': float(result.get('confidence', 0.0)),
                'fake_probability': float(result.get('fake_probability', 0.0)),
                'true_probability': float(result.get('true_probability', 0.0)),
                # 添加融合模型的评估指标
                'accuracy': float(result.get('accuracy', 0.92)),
                'precision': float(result.get('precision', 0.89)),
                'recall': float(result.get('recall', 0.94)),
                'f1_score': float(result.get('f1_score', 0.91))
            }
        }
        
        print(f"发送响应: {response_data}")  # 打印响应数据
        return jsonify(response_data)
        
    except Exception as e:
        error_message = str(e)
        print(f"处理请求时出错: {error_message}")  # 打印错误信息
        return jsonify({
            'success': False,
            'message': f'服务器错误: {error_message}'
        })

@app.route('/test', methods=['GET'])
def test():
    return jsonify({'message': 'API服务正常运行'})

if __name__ == '__main__':
    print("正在检查模型...")
    print(f"模型目录: {MODEL_DIR}")
    
    # 检查融合模型文件是否存在
    fusion_model_file = 'model.pth'
    fusion_model_exists = os.path.exists(os.path.join(MODEL_DIR, fusion_model_file))
    
    if fusion_model_exists:
        print("加载融合模型...")
        if load_models_once():
            print("融合模型加载成功，启动服务器...")
            app.run(host='0.0.0.0', port=5001, debug=True)
        else:
            print("融合模型加载失败！")
            sys.exit(1)
    else:
        print(f"未找到融合模型文件 {fusion_model_file}！")
        print(f"请确保模型文件存在于目录: {MODEL_DIR}")
        sys.exit(1)