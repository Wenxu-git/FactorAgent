import logging
import os
from datetime import datetime

def setup_logger(log_dir="./logs"):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. 主日志 (DEBUG级别，记录所有Prompt和详细报错)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/system_{timestamp}.log", encoding='utf-8'),
            logging.StreamHandler() # 控制台也打印
        ]
    )

    # 2. 因子结果专用日志 (INFO级别，只记录产出的因子)
    factor_logger = logging.getLogger("FactorOutput")
    factor_logger.setLevel(logging.INFO)
    f_handler = logging.FileHandler(f"{log_dir}/factors_{timestamp}.csv", encoding='utf-8')
    f_handler.setFormatter(logging.Formatter('%(asctime)s,%(message)s'))
    factor_logger.addHandler(f_handler)
    
    # 抑制一些第三方库的啰嗦日志
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    return logging.getLogger("Orchestrator"), factor_logger