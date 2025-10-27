—j#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
å•æ¬¡è¶…å‚æ•°è¯„ä¼°è„šæœ¬
è¯„ä¼°å•ç»„è¶…å‚æ•°çš„æ€§èƒ½
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from datetime import datetime
import logging
import matplotlib.pyplot as plt

# é…ç½®æ—¥å¿—
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# æ·»åŠ é¡¹ç›®æ ¹ç›®å½•åˆ°ç³»ç»Ÿè·¯å¾„
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# å¯¼å…¥è‡ªå®šä¹‰æ¨¡å—
from testWordModel.TextProcessingModel import TextProcessingModel
from testPictureModel.ImageProcessingModel import ImageProcessingModel
from fusionModelsnew.TransformerFusionModel import FusionModelWrapper
from fusionModelsnew.enhanced_train_functions import train_model_with_adversarial, evaluate_model

def set_seed(seed):
    """è®¾ç½®éšæœºç§å­"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    logger.info(f"Random seed set to {seed}")

def setup_device(device_name='auto'):
    """è®¾ç½®è®¾å¤‡"""
    if device_name == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_name)
    logger.info(f"Using device: {device}")
    return device

def parse_args():
    parser = argparse.ArgumentParser(description='å¤šæ¨¡æ€èåˆæ¨¡å‹å•æ¬¡è¶…å‚æ•°è¯„ä¼°')
    
    # æ•°æ®å‚æ•°
    parser.add_argument('--train_file', type=str, default='/root/models/data/train.csv', help='è®­ç»ƒæ•°æ®æ–‡ä»¶')
    parser.add_argument('--val_file', type=str, default='/root/models/data/val.csv', help='éªŒè¯æ•°æ®æ–‡ä»¶')
    parser.add_argument('--test_file', type=str, default='/root/models/data/test.csv', help='æµ‹è¯•æ•°æ®æ–‡ä»¶')
    parser.add_argument('--images_dir', type=str, default='/root/models/data/images', help='å›¾åƒç›®å½•')
    
    # æ¨¡å‹å‚æ•°
    parser.add_argument('--bert_model', type=str, default='/root/models/model_cache(new)/bert-base-chinese', help='BERTæ¨¡å‹')
    parser.add_argument('--clip_model', type=str, default='/root/models/model_cache(new)/clip-vit-base-patch32', help='CLIPæ¨¡å‹')
    parser.add_argument('--num_classes', type=int, default=2, help='åˆ†ç±»ç±»åˆ«æ•°')
    parser.add_argument('--fusion_dim', type=int, default=512, help='èåˆç»´åº¦')
    
    # è®­ç»ƒå‚æ•°
    parser.add_argument('--batch_size', type=int, default=16, help='æ‰¹æ¬¡å¤§å°')
    parser.add_argument('--num_epochs', type=int, default=3, help='è®­ç»ƒè½®æ•°')
    parser.add_argument('--lr', type=float, default=2e-5, help='å­¦ä¹ ç‡')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='æƒé‡è¡°å‡')
    parser.add_argument('--scheduler_type', type=str, default='cosine', choices=['cosine', 'linear', 'step', 'plateau'], help='å­¦ä¹ ç‡è°ƒåº¦å™¨ç±»å‹')
    parser.add_argument('--adv_method', type=str, default='fgm', choices=['fgm', 'pgd', 'none'], help='å¯¹æŠ—è®­ç»ƒæ–¹æ³•')
    parser.add_argument('--adv_epsilon', type=float, default=1.0, help='å¯¹æŠ—æ‰°åŠ¨å¤§å°')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='æ¢¯åº¦ç´¯ç§¯æ­¥æ•°ï¼Œç”¨äºæ¨¡æ‹Ÿæ›´å¤§çš„æ‰¹æ¬¡å¤§å°')
    parser.add_argument('--seed', type=int, default=42, help='éšæœºç§å­')
    parser.add_argument('--device', type=str, default='auto', help='è®¾å¤‡')
    parser.add_argument('--use_amp', action='store_true', help='æ˜¯å¦ä½¿ç”¨æ··åˆç²¾åº¦è®­ç»ƒ')
    
    return parser.parse_args()

def main():
    # è§£æå‘½ä»¤è¡Œå‚æ•°
    args = parse_args()
    
    # è®¾ç½®éšæœºç§å­
    set_seed(args.seed)
    
    # è®¾ç½®è®¾å¤‡
    device = setup_device(args.device)
    
    # åˆ›å»ºç»“æœç›®å½•
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = f"eval_results_{timestamp}"
    os.makedirs(result_dir, exist_ok=True)
    
    # ä¿å­˜å‚æ•°
    with open(f"{result_dir}/params.json", 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # è®°å½•è¶…å‚æ•°
    logger.info("è¶…å‚æ•°é…ç½®:")
    logger.info(f"  å­¦ä¹ ç‡: {args.lr}")
    logger.info(f"  æ‰¹æ¬¡å¤§å°: {args.batch_size}")
    logger.info(f"  èåˆç»´åº¦: {args.fusion_dim}")
    logger.info(f"  æƒé‡è¡°å‡: {args.weight_decay}")
    logger.info(f"  å¯¹æŠ—è®­ç»ƒæ–¹æ³•: {args.adv_method}")
    
    try:
        # è®¾ç½®è®¡ç®—è®¾å¤‡
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"ä½¿ç”¨è®¾å¤‡: {device}")
        
        # åˆ›å»ºæ¨¡å‹
        logger.info("åˆ›å»ºæ–‡æœ¬å¤„ç†æ¨¡å‹...")
        text_model = TextProcessingModel(
            num_classes=args.num_classes,
            bert_model_path=args.bert_model,
            clip_model_path=args.clip_model,
            use_local_models=True
        )
        
        logger.info("åˆ›å»ºå›¾åƒå¤„ç†æ¨¡å‹...")
        image_model = ImageProcessingModel(
            num_classes=args.num_classes,
            clip_model_path=args.clip_model,
            use_local_models=True
        )
        
        logger.info("åˆ›å»ºèåˆæ¨¡å‹...")
        model = FusionModelWrapper(
            text_model=text_model,
            image_model=image_model,
            fusion_dim=args.fusion_dim,
            num_classes=args.num_classes
        )
        
        # å°†æ¨¡å‹ç§»åŠ¨åˆ°æŒ‡å®šè®¾å¤‡
        logger.info(f"å°†æ¨¡å‹ç§»åŠ¨åˆ°è®¾å¤‡: {device}")
        
        # é¦–å…ˆå°†æ‰€æœ‰æ¨¡å‹ç§»åŠ¨åˆ°CPUï¼Œç„¶åå†ç§»åŠ¨åˆ°æŒ‡å®šè®¾å¤‡ï¼Œç¡®ä¿å®Œå…¨é‡ç½®è®¾å¤‡çŠ¶æ€
        text_model = text_model.cpu()
        image_model = image_model.cpu()
        model = model.cpu()
        
        # ç„¶åå°†æ¨¡å‹ç§»åŠ¨åˆ°æŒ‡å®šè®¾å¤‡
        text_model = text_model.to(device)
        image_model = image_model.to(device)
        model = model.to(device)
        
        # éªŒè¯æ¨¡å‹å‚æ•°æ˜¯å¦åœ¨æŒ‡å®šè®¾å¤‡ä¸Š
        for name, param in model.named_parameters():
            if param.device != device:
                logger.warning(f"å‚æ•° {name} ä¸åœ¨è®¾å¤‡ {device} ä¸Šï¼Œè€Œæ˜¯åœ¨ {param.device} ä¸Š")
                param.data = param.data.to(device)
        
        # ç¡®ä¿æ¨¡å‹çš„ç¼“å†²åŒºä¹Ÿåœ¨æŒ‡å®šè®¾å¤‡ä¸Š
        for name, buffer in model.named_buffers():
            if buffer.device != device:
                logger.warning(f"ç¼“å†²åŒº {name} ä¸åœ¨è®¾å¤‡ {device} ä¸Šï¼Œè€Œæ˜¯åœ¨ {buffer.device} ä¸Š")
                buffer.data = buffer.data.to(device)
        
        # å‡†å¤‡æ•°æ®
        import pandas as pd
        logger.info("åŠ è½½æ•°æ®...")
        train_df = pd.read_csv(args.train_file)
        val_df = pd.read_csv(args.val_file)
        
        # æ£€æŸ¥åˆ—å
        logger.info(f"æ•°æ®åˆ—å: {train_df.columns.tolist()}")
        
        # ä¿æŒåŸå§‹åˆ—åï¼Œä¸é‡å‘½å'path'åˆ—
        logger.info("ä¿æŒåŸå§‹åˆ—åï¼Œä¸é‡å‘½å'path'åˆ—")
        
        # åŠ è½½åˆ†è¯å™¨å’Œå¤„ç†å™¨
        from transformers import BertTokenizer, CLIPProcessor, CLIPTokenizer
        
        # åŠ è½½BERTåˆ†è¯å™¨
        logger.info(f"åŠ è½½BERTåˆ†è¯å™¨: {args.bert_model}")
        bert_tokenizer = BertTokenizer.from_pretrained(args.bert_model, local_files_only=True)
        
        # åŠ è½½CLIPåˆ†è¯å™¨å’Œå¤„ç†å™¨
        logger.info(f"åŠ è½½CLIPåˆ†è¯å™¨å’Œå¤„ç†å™¨: {args.clip_model}")
        clip_tokenizer = CLIPTokenizer.from_pretrained(args.clip_model, local_files_only=True)
        clip_processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
        
        # åˆ›å»ºæ•°æ®é›†
        from fusionModelsnew.enhanced_train_fusion_model import EnhancedMultiModalDataset
        
        # å°†DataFrameä¿å­˜ä¸ºä¸´æ—¶CSVæ–‡ä»¶
        train_csv_path = os.path.join(result_dir, 'train_temp.csv')
        val_csv_path = os.path.join(result_dir, 'val_temp.csv')
        train_df.to_csv(train_csv_path, index=False)
        val_df.to_csv(val_csv_path, index=False)
        
        # åˆ›å»ºæ•°æ®é›†
        train_dataset = EnhancedMultiModalDataset(
            data_file=train_csv_path,
            images_dir=args.images_dir,
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=clip_tokenizer,
            clip_processor=clip_processor,
            augment=True,
            split='train',
            text_augment_prob=0.3,
            image_augment_prob=0.5
        )
        
        val_dataset = EnhancedMultiModalDataset(
            data_file=val_csv_path,
            images_dir=args.images_dir,
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=clip_tokenizer,
            clip_processor=clip_processor,
            augment=False,
            split='val',
            text_augment_prob=0.0,
            image_augment_prob=0.0
        )
        
        # åˆ›å»ºæ•°æ®åŠ è½½å™¨
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True  # å°†æ•°æ®ç§»åŠ¨åˆ°GPU
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True  # å°†æ•°æ®ç§»åŠ¨åˆ°GPU
        )
        
        # è®­ç»ƒæ¨¡å‹
        from fusionModelsnew.enhanced_train_functions import train_model_with_adversarial
        
        # å‡†å¤‡å¯¹æŠ—è®­ç»ƒå‚æ•°
        adv_params = {
            'epsilon': args.adv_epsilon,
            'emb_names': [
                'text_model.bert.embeddings.word_embeddings.weight',  # BERTè¯åµŒå…¥
                'text_model.clip_text.text_model.embeddings.token_embedding.weight',  # CLIPæ–‡æœ¬åµŒå…¥
                'image_model.clip_vision.vision_model.embeddings.patch_embedding.weight'  # CLIPå›¾åƒåµŒå…¥
            ]
        }
        
        # è®°å½•å¯¹æŠ—è®­ç»ƒç›®æ ‡åµŒå…¥å±‚
        logger.info(f"  å¯¹æŠ—ç›®æ ‡åµŒå…¥å±‚: {adv_params['emb_names']}")
        logger.info(f"  æ¢¯åº¦ç´¯ç§¯æ­¥æ•°: {args.gradient_accumulation_steps}")
        
        # è®­ç»ƒæ¨¡å‹
        model, history = train_model_with_adversarial(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_epochs=args.num_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            save_path=os.path.join(result_dir, 'best_model.pth'),
            gradient_accumulation_steps=args.gradient_accumulation_steps,  # ä½¿ç”¨æ¢¯åº¦ç´¯ç§¯æ­¥æ•°
            adv_method=args.adv_method,
            adv_params=adv_params,
            use_amp=args.use_amp,
            scheduler_type=args.scheduler_type
        )
        
        logger.info("Training completed successfully.")
        logger.info(f"Final training accuracy: {history['train_acc'][-1]:.4f}")
        logger.info(f"Final validation accuracy: {history['val_acc'][-1]:.4f}")
        
        # ä¿å­˜è®­ç»ƒå†å²
        with open(f"{result_dir}/training_history.json", 'w') as f:
            # å°†NumPyæ•°ç»„è½¬æ¢ä¸ºåˆ—è¡¨
            history_serializable = {}
            for key, value in history.items():
                if isinstance(value, list):
                    history_serializable[key] = []
                    for item in value:
                        if isinstance(item, np.ndarray):
                            history_serializable[key].append(item.tolist())
                        else:
                            history_serializable[key].append(item)
                else:
                    history_serializable[key] = value
            
            json.dump(history_serializable, f, indent=2)
        
        # ç»˜åˆ¶è®­ç»ƒå†å²
        from fusionModelsnew.enhanced_train_functions import plot_training_history
        plot_training_history(history, save_path=f"{result_dir}/training_history.png")
        
        # è¯„ä¼°æœ€ä½³æ¨¡å‹
        logger.info("è¯„ä¼°æœ€ä½³æ¨¡å‹...")
        model.load_state_dict(torch.load(f"{result_dir}/best_model.pth"))
        test_metrics = evaluate_model(model, val_loader, device)
        
        # ä¿å­˜è¯„ä¼°ç»“æœ
        with open(f"{result_dir}/evaluation_results.json", 'w') as f:
            # å°†NumPyå€¼è½¬æ¢ä¸ºPythonæ ‡å‡†ç±»å‹
            metrics_serializable = {}
            for key, value in test_metrics.items():
                if isinstance(value, np.ndarray):
                    metrics_serializable[key] = value.tolist()
                elif isinstance(value, np.float32) or isinstance(value, np.float64):
                    metrics_serializable[key] = float(value)
                elif isinstance(value, np.int32) or isinstance(value, np.int64):
                    metrics_serializable[key] = int(value)
                else:
                    metrics_serializable[key] = value
            
            json.dump(metrics_serializable, f, indent=2)
        
        # è¾“å‡ºè¯„ä¼°ç»“æœ
        logger.info("è¯„ä¼°ç»“æœ:")
        logger.info(f"  å‡†ç¡®ç‡: {test_metrics['accuracy']:.4f}")
        logger.info(f"  ç²¾ç¡®ç‡: {test_metrics['precision']:.4f}")
        logger.info(f"  å¬å›ç‡: {test_metrics['recall']:.4f}")
        logger.info(f"  F1åˆ†æ•°: {test_metrics['f1']:.4f}")
        
        logger.info(f"è¯„ä¼°å®Œæˆã€‚ç»“æœä¿å­˜åˆ° {result_dir}")
        
    except Exception as e:
        logger.error(f"è¯„ä¼°å¤±è´¥: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()
› ›¨
¨Á# Á#Á#
Á#Ë* Ë*Ÿ-
Ÿ-„. „.ú2
ú2ŠJ ŠJ¢J
¢J«J «J¯J
¯J°J °J±J
±J²J ²JµJ
µJ¸J ¸J¹J
¹JÆJ ÆJÇJ
ÇJÉJ ÉJÑJ
ÑJÓJ ÓJÖJ
ÖJ×J ×JÚJ
ÚJÛJ ÛJÜJ
ÜJİJ İJáJ
áJïJ ïJõJ
õJöJ öJøJ
øJùJ ùJıJ
ıJŠK ŠKK
K‘K ‘K’K
’K”K ”K–K
–K˜K ˜KœK
œKK K·K
·KÀK ÀKÓK
ÓKäK äK¼L
¼LÍL ÍLÒL
ÒLÓL ÓLÖL
ÖL×L ×LØL
ØLÙL ÙLÚL
ÚLÛL ÛLİL
İLŞL ŞLàL
àLáL áLåL
åLæL æLìL
ìLíL íLüL
üLıL ıLM
MƒM ƒM‡M
‡M‰M ‰MŠM
ŠMŒM ŒMM
M’M ’MšM
šM›M ›M©M
©M¶M ¶M·M
·M¸M ¸MºM
ºM¾M ¾MÂM
ÂMÊM ÊM§N
§N¨N ¨N¬N
¬N®N ®N°N
°N±N ±N´N
´NµN µN¶N
¶N·N ·NºN
ºN¼N ¼NÁN
ÁNÊN ÊN‘O
‘OºO ºOÁO
ÁOÙP ÙPÜP
ÜPİP İPŞP
ŞPàP àPãP
ãPäP äPåP
åPôP ôPıP
ıPşP şP‹Q
‹QQ QœQ
œQŸQ ŸQ¢Q
¢Q£Q £Q¤Q
¤Q´Q ´QºQ
ºQ»Q »Q¼Q
¼Q¾Q ¾QÀQ
ÀQÆQ ÆQõQ
õQöQ öQúQ
úQûQ ûQ‰R
‰RŠR ŠRŒR
ŒRR RR
RR R‘R
‘R’R ’R”R
”R¢R ¢R¥R
¥R¦R ¦R§R
§R¨R ¨R¬R
¬R­R ­RºR
ºR»R »R½R
½R¾R ¾RÆR
ÆRÇR ÇRÈR
ÈRÉR ÉRÕR
ÕRÖR ÖRÛR
ÛRÜR ÜRŞR
ŞRéR éRûR
ûR·S ·S¹S
¹SºS ºS»S
»SÀS ÀSÄS
ÄSöS öSüS
üSıS ıSşS
şS€T €TƒT
ƒT„T „T‡T
‡T‰T ‰T•T
•T–T –T¹T
¹T¼T ¼T¾T
¾T¿T ¿TÁT
ÁTÂT ÂT×T
×TÙT ÙTÛT
ÛTİT İTÿT
ÿT€U €U„U
„U…U …UŒU
ŒUU U‘U
‘U’U ’U•U
•U˜U ˜UœU
œUU U¥U
¥U¦U ¦U±U
±U»U »UV
VÏV ÏVÒV
ÒVîY îYñY
ñYóY óY÷Y
÷Y—j 2Gfile:///root/models/fusionModelsnew/single_hyperparameter_evaluation.py