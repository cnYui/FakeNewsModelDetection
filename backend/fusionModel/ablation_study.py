def run_ablation_study(test_data_path, test_images_dir, model_path, output_dir=None, batch_size=16):
    """
    运行消融研究，测试不同特征组合的效果
    
    Args:
        test_data_path: 测试数据路径
        test_images_dir: 测试图像目录
        model_path: 模型路径
        output_dir: 输出目录
        batch_size: 批次大小
    
    Returns:
        结果字典
    """
    # 设置输出目录
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = setup_mps_device()
    print(f"使用设备: {device}")
    
    # 加载测试数据
    test_dataset = MultiModalDataset(
        data_path=test_data_path,
        images_dir=test_images_dir,
        transform=get_transforms(train=False)
    )
    
    print(f"加载了 {len(test_dataset)} 个测试样本")
    
    # 分析数据集
    analyze_dataset(test_dataset)
    
    # 加载模型状态字典
    print(f"\n加载模型: {model_path}")
    try:
        state_dict = torch.load(model_path, map_location=device)
        print("成功加载模型状态字典")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return {"error": f"加载模型失败: {e}"}
    
    # 创建模型
    model = MultiModalFusionTransformer(
        num_classes=2,
        bert_hidden_size=768,
        clip_text_hidden_size=512,
        resnet_hidden_size=2048,
        clip_vision_hidden_size=768,
        fusion_output_size=512,
        dropout=0.1
    ).to(device)
    
    # 加载状态字典
    try:
        model.load_state_dict(state_dict, strict=True)
        print("成功加载模型参数")
    except Exception as e:
        print(f"加载模型参数失败: {e}")
        return {"error": f"加载模型参数失败: {e}"}
    
    # 检查模型权重
    check_model_weights(model)
    
    # 可视化分类器权重
    if output_dir:
        visualize_classifier_weights(model, os.path.join(output_dir, "classifier_weights"))
    
    # 定义特征组合
    feature_combinations = [
        {"name": "All Features", "use_bert": True, "use_clip_text": True, "use_resnet": True, "use_clip_vision": True},
        {"name": "No BERT", "use_bert": False, "use_clip_text": True, "use_resnet": True, "use_clip_vision": True},
        {"name": "No CLIP Text", "use_bert": True, "use_clip_text": False, "use_resnet": True, "use_clip_vision": True},
        {"name": "No ResNet", "use_bert": True, "use_clip_text": True, "use_resnet": False, "use_clip_vision": True},
        {"name": "No CLIP Vision", "use_bert": True, "use_clip_text": True, "use_resnet": True, "use_clip_vision": False},
        {"name": "Text Only", "use_bert": True, "use_clip_text": True, "use_resnet": False, "use_clip_vision": False},
        {"name": "Vision Only", "use_bert": False, "use_clip_text": False, "use_resnet": True, "use_clip_vision": True},
        {"name": "BERT + ResNet", "use_bert": True, "use_clip_text": False, "use_resnet": True, "use_clip_vision": False},
        {"name": "CLIP Text + CLIP Vision", "use_bert": False, "use_clip_text": True, "use_resnet": False, "use_clip_vision": True},
    ]
    
    # 运行每种特征组合的评估
    results = {}
    all_outputs = {}
    all_features = {}
    
    for combo in feature_combinations:
        print(f"\n评估特征组合: {combo['name']}")
        
        # 创建包装模型
        wrapper_model = AblationModelWrapper(
            fusion_model=model,
            use_bert=combo["use_bert"],
            use_clip_text=combo["use_clip_text"],
            use_resnet=combo["use_resnet"],
            use_clip_vision=combo["use_clip_vision"]
        ).to(device)
        
        # 评估模型
        eval_results, outputs, fused_features = evaluate_model_with_ablation(
            model=wrapper_model,
            test_dataset=test_dataset,
            device=device,
            batch_size=batch_size
        )
        
        # 保存结果
        results[combo["name"]] = eval_results
        
        # 保存输出和特征用于后续分析
        if outputs is not None and len(outputs) > 0:
            all_outputs[combo["name"]] = outputs
        
        if fused_features is not None and len(fused_features) > 0:
            all_features[combo["name"]] = fused_features
    
    # 分析特征相关性
    if len(all_features) > 1:
        feature_correlation_results = analyze_feature_correlation(all_features)
        results["feature_correlation"] = feature_correlation_results
    
    # 分析模型输出一致性
    if len(all_outputs) > 1:
        output_consistency_results = analyze_output_consistency(all_outputs)
        results["output_consistency"] = output_consistency_results
        
        # 可视化模型输出分布
        if output_dir:
            visualize_output_distributions(all_outputs, os.path.join(output_dir, "output_distributions"))
    
    # 保存结果
    if output_dir:
        results_path = os.path.join(output_dir, "ablation_study_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n结果已保存到: {results_path}")
    
    # 打印总结
    print("\n消融研究结果总结:")
    for combo_name, eval_results in results.items():
        if isinstance(eval_results, dict) and "accuracy" in eval_results:
            print(f"  {combo_name}: 准确率 = {eval_results['accuracy']:.4f}, F1 = {eval_results['f1']:.4f}")
    
    return results
