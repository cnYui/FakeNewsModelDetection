import torch
import os

def check_cuda_availability():
    """检查CUDA是否可用并打印详细信息"""
    print("=" * 50)
    print("CUDA可用性检查")
    print("=" * 50)
    
    # 基本信息
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    
    # 如果CUDA可用，打印详细信息
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"cuDNN版本: {torch.backends.cudnn.version()}")
        print(f"CUDA设备数量: {torch.cuda.device_count()}")
        print(f"当前CUDA设备: {torch.cuda.current_device()}")
        print(f"CUDA设备名称: {torch.cuda.get_device_name(0)}")
        
        # 显示设备属性
        device_props = torch.cuda.get_device_properties(0)
        print("\nCUDA设备属性:")
        print(f"  设备名称: {device_props.name}")
        print(f"  总内存: {device_props.total_memory / 1024 / 1024 / 1024:.2f} GB")
        print(f"  多处理器数量: {device_props.multi_processor_count}")
        
        # 测试内存分配
        print("\n测试CUDA内存分配...")
        try:
            # 尝试分配1GB内存
            test_tensor = torch.zeros((1024, 1024, 1024), device='cuda')
            print("  成功分配1GB CUDA内存")
            del test_tensor
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  内存分配测试失败: {e}")
    else:
        print("\nCUDA不可用，可能的原因:")
        print("1. PyTorch安装时没有CUDA支持")
        print("2. 系统中没有NVIDIA GPU")
        print("3. NVIDIA驱动程序未正确安装")
        print("4. CUDA工具包未正确安装或版本不兼容")
        
        print("\n解决方案:")
        print("1. 使用以下命令安装带CUDA支持的PyTorch:")
        print("   pip3 install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121")
        print("2. 确保NVIDIA驱动程序已正确安装")
        print("3. 检查环境变量设置")
    
    print("\n环境变量:")
    for var in ['CUDA_VISIBLE_DEVICES', 'CUDA_LAUNCH_BLOCKING']:
        print(f"  {var}: {os.environ.get(var, '未设置')}")
    
    print("=" * 50)

if __name__ == "__main__":
    check_cuda_availability()
