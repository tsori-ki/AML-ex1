import argparse
import os
from datasets import load_dataset
from transformers import (
	AutoTokenizer,
	AutoModelForSequenceClassification,
	Trainer,
	TrainingArguments,
	DataCollatorWithPadding,
	HfArgumentParser
)
import evaluate
import wandb

def parse_args():
	parser = argparse.ArgumentParser(description="Fine-tune BERT for MRPC paraphrase detection")
	parser.add_argument('--max_train_samples', type=int, default=-1)
	parser.add_argument('--max_eval_samples', type=int, default=-1)
	parser.add_argument('--max_predict_samples', type=int, default=-1)
	parser.add_argument('--num_train_epochs', type=int, default=3)
	parser.add_argument('--lr', type=float, default=2e-5)
	parser.add_argument('--batch_size', type=int, default=8)
	parser.add_argument('--do_train', action='store_true')
	parser.add_argument('--do_predict', action='store_true')
	parser.add_argument('--model_path', type=str, default=None)
	args = parser.parse_args()
	return args

def main():
	args = parse_args()

	# SECTION 2: Data Loading and Preprocessing
	raw_datasets = load_dataset('glue', 'mrpc')
	tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

	def tokenize_function(examples):
		return tokenizer(
			examples['sentence1'],
			examples['sentence2'],
			truncation=True,
			max_length=tokenizer.model_max_length
		)

	data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=None)

	tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

	# Subset datasets if needed
	train_dataset = tokenized_datasets['train']
	eval_dataset = tokenized_datasets['validation']
	test_dataset = tokenized_datasets['test']

	if args.max_train_samples != -1:
		train_dataset = train_dataset.select(range(args.max_train_samples))
	if args.max_eval_samples != -1:
		eval_dataset = eval_dataset.select(range(args.max_eval_samples))
	if args.max_predict_samples != -1:
		test_dataset = test_dataset.select(range(args.max_predict_samples))

	# Remove unused columns for Trainer
	train_dataset = train_dataset.remove_columns([col for col in train_dataset.column_names if col not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']])
	eval_dataset = eval_dataset.remove_columns([col for col in eval_dataset.column_names if col not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']])
	test_dataset = test_dataset.remove_columns([col for col in test_dataset.column_names if col not in ['input_ids', 'token_type_ids', 'attention_mask']])


	# SECTION 3: Training Pipeline
	if args.do_train:
		model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
		wandb.init(project="anlp-ex1-mrpc", config=vars(args))

		metric = evaluate.load('accuracy')
		def compute_metrics(eval_pred):
			logits, labels = eval_pred
			predictions = logits.argmax(axis=-1)
			return metric.compute(predictions=predictions, references=labels)

		training_args = TrainingArguments(
			output_dir="./results",
			num_train_epochs=args.num_train_epochs,
			per_device_train_batch_size=args.batch_size,
			per_device_eval_batch_size=args.batch_size,
			learning_rate=args.lr,
			eval_strategy="epoch",
			logging_strategy="steps",
			logging_steps=1,
			report_to=["wandb"],
			save_strategy="no",
			load_best_model_at_end=False,
			disable_tqdm=False,
		)

		trainer = Trainer(
			model=model,
			args=training_args,
			train_dataset=train_dataset,
			eval_dataset=eval_dataset,
			processing_class=tokenizer,
			data_collator=data_collator,
			compute_metrics=compute_metrics,
		)

		trainer.train()
		# Save model for prediction
		trainer.save_model("./trained_model")
		wandb.finish()

	# SECTION 4: Prediction Pipeline
	if args.do_predict:
		model_path = args.model_path if args.model_path else "./trained_model"
		model = AutoModelForSequenceClassification.from_pretrained(model_path)
		trainer = Trainer(
			model=model,
			processing_class=tokenizer,
			data_collator=data_collator,
		)
		predictions = trainer.predict(test_dataset)
		pred_labels = predictions.predictions.argmax(axis=-1)

		# Load the raw dataset again to get the original text
		raw_test_dataset = load_dataset('glue', 'mrpc', split='test')
		if args.max_predict_samples != -1:
			raw_test_dataset = raw_test_dataset.select(range(args.max_predict_samples))

		with open("predictions.txt", "w", encoding="utf-8") as f:
			for i, label in enumerate(pred_labels):
				sentence1 = raw_test_dataset[i]['sentence1']
				sentence2 = raw_test_dataset[i]['sentence2']
				f.write(f"{sentence1}###{sentence2}###{label}\n")

if __name__ == "__main__":
	main()
