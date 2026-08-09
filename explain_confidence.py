import argparse
import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from train_mtl import DebertaMTL, DebertaMTLConfig, ECO_GRADES, prepare_dataset
from sentence_transformers import SentenceTransformer
import joblib

def explain_prediction(ingredients_text: str, stage2_model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Stage 1: Category Prediction
    print("\n--- Stage 1: Category Prediction ---")
    try:
        stage1_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        stage1_mlp = joblib.load('models/stage1_category_mlp.pkl')
        with open('data/category_mapping.json', 'r') as f:
            cat_map = json.load(f)
        id2cat = {v: k for k, v in cat_map.items()}
    except Exception as e:
        print(f"Error loading Stage 1 models/data: {e}")
        return

    emb = stage1_encoder.encode([ingredients_text])
    cluster_probs = stage1_mlp.predict_proba(emb)[0]
    cluster_id = int(np.argmax(cluster_probs))
    cluster_conf = cluster_probs[cluster_id]
    
    # Let's see what category that is (grab one example from that cluster)
    cat_name = id2cat.get(cluster_id, "Unknown")
    print(f"Predicted Cluster: {cluster_id} (e.g. {cat_name}) | Confidence: {cluster_conf*100:.1f}%")

    # 2. Stage 2: Eco-Score Prediction & Attribution
    print("\n--- Stage 2: Eco-Score Prediction & Attribution ---")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    config = DebertaMTLConfig()
    try:
        model = DebertaMTL.from_pretrained(stage2_model_path, config=config)
    except Exception as e:
        print(f"Error loading Stage 2 model: {e}")
        return
        
    model.to(device)
    model.eval()

    inputs = tokenizer(
        ingredients_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256
    )
    
    # We need embeddings to compute gradients
    # In DeBERTa, the word embeddings are here:
    embeddings = model.deberta.embeddings.word_embeddings(inputs["input_ids"].to(device))
    embeddings.retain_grad()

    # Pass the embeddings through the model
    # We bypass the word embedding layer by providing inputs_embeds
    attention_mask = inputs["attention_mask"].to(device)
    cluster_tensor = torch.tensor([cluster_id], dtype=torch.long).to(device)

    # DeBERTa-v2 forward pass with inputs_embeds
    outputs = model.deberta(
        inputs_embeds=embeddings,
        attention_mask=attention_mask
    )
    
    sequence_output = outputs[0]
    cls_token_state = sequence_output[:, 0, :]
    
    one_hot = torch.nn.functional.one_hot(cluster_tensor, num_classes=100).float()
    cls_token_state = torch.cat([cls_token_state, one_hot], dim=-1)
    
    logits = model.eco_classifier(cls_token_state)
    probs = torch.softmax(logits, dim=-1)[0]
    pred_idx = torch.argmax(probs).item()
    pred_grade = ECO_GRADES[pred_idx].upper()
    confidence = probs[pred_idx].item()
    
    print(f"Predicted Eco-Score: {pred_grade} (Confidence: {confidence*100:.1f}%)")

    # Gradient-based Saliency (Input x Gradient)
    model.zero_grad()
    logits[0, pred_idx].backward()
    
    grad = embeddings.grad[0] # (seq_len, hidden_size)
    emb_val = embeddings[0]   # (seq_len, hidden_size)
    
    # Dot product of embedding and gradient
    saliency = torch.sum(emb_val * grad, dim=-1).detach().cpu().numpy()
    
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    print("\nTop Ingredient Attributions (Input × Gradient Saliency):")
    # Filter out special tokens
    word_scores = []
    for token, score in zip(tokens, saliency):
        if token not in ['[CLS]', '[SEP]', '[PAD]']:
            clean_token = token.replace(' ', '')
            word_scores.append((clean_token, score))
            
    # Group subwords roughly
    grouped = {}
    for word, score in word_scores:
        if word.startswith(' ') or len(grouped) == 0:
            grouped[word.strip()] = score
        else:
            last_key = list(grouped.keys())[-1]
            grouped[last_key + word] = max(grouped[last_key], score) # heuristic max
            
    sorted_words = sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)
    
    # Normalize scores to 0-1 for display
    max_val = max([abs(v) for k, v in sorted_words]) if sorted_words else 1
    
    for word, score in sorted_words[:10]:
        norm_score = abs(score) / max_val
        print(f"  {word:20s}: {norm_score:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True, help="Ingredients text")
    parser.add_argument("--model", type=str, default="models/deberta_mtl_train_part1/best_model", help="Path to Stage 2 model")
    args = parser.parse_args()
    
    explain_prediction(args.text, args.model)
