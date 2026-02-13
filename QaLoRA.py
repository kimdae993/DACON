import os
import torch
import shutil
from pathlib import Path

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 설정값
MODEL_ID = "./base_model" 
OUT_DIR  = "./model"          
DATASET_ID = "LGAI-EXAONE/MANTA-1M"

# 1. 토크나이저 및 모델 로드 (4-bit Quantization 설정)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token # 패딩 토큰 설정

# QaLoRA를 위한 BitsAndBytes 설정
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,       # 중첩 양자화
    bnb_4bit_quant_type="nf4",            # QaLoRA의 핵심인 NF4 데이터 타입
    bnb_4bit_compute_dtype=torch.bfloat16 # 계산에 사용할 자료형
)

print("[INFO] 4비트 양자화 모델 로드 중...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

# 2. 모델 학습 준비 (Gradient Checkpointing 등 효율화)
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

# 3. LoRA(QaLoRA) 설정
# target_modules는 모델 구조(EXAONE 등)에 따라 'query_key_value' 혹은 'q_proj', 'v_proj'로 수정 필요
lora_config = LoraConfig(
    r=16, 
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], # 모델 레이어 이름에 맞게 조정
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 4. 데이터셋 로드 및 전처리
print("[INFO] 데이터 로드 및 전처리 중...")
ds = load_dataset(DATASET_ID, split="train[:1000]") # 샘플링 개수 조정 가능

def tokenize_function(example):
    text = tokenizer.apply_chat_template(example["conversations"], tokenize=False, add_generation_prompt=True)
    return tokenizer(text, truncation=True, max_length=512)

tokenized_ds = ds.map(tokenize_function, remove_columns=ds.column_names)

# 5. 학습 인자 설정 (TrainingArguments)
training_args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True, # GPU가 지원한다면 bfloat16 사용
    optim="paged_adamw_8bit" # QaLoRA 최적화용 옵티마이저
)

# 6. 트레이너 실행
trainer = Trainer(
    model=model,
    train_dataset=tokenized_ds,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

print("[INFO] QaLoRA 학습 시작...")
trainer.train()

# 7. 최종 모델(어댑터) 저장
print("[INFO] 모델 저장 중...")
trainer.model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)

# 8. 압축 파일 생성
shutil.make_archive("baseline_submit", "zip", root_dir=".", base_dir=OUT_DIR)
print("[INFO] 완료: baseline_submit.zip")