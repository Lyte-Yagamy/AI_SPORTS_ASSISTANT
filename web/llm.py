import os
import json
import re
import requests
from pathlib import Path

# Load environment variables from .env file if it exists
def load_env():
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('=', 1)
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = parts[1].strip().strip('"').strip("'")
                    os.environ[key] = val

load_env()

def generate_coaching_feedback(analysis_type, sub_type, scores):
    """
    Generate professional biomechanical feedback points using Gemini or OpenAI.
    Returns a list of strings, or None on failure (triggering fallback).
    """
    gemini_key = os.environ.get('GEMINI_API_KEY')
    openai_key = os.environ.get('OPENAI_API_KEY')
    
    if not gemini_key and not openai_key:
        print("[LLM Feedback] No API keys found in environment. Falling back to rule-based feedback.")
        return None

    # Format scores for the prompt
    score_summary = ""
    if analysis_type == 'batting':
        score_summary = f"Shot Analysed: {sub_type}\n"
        for key, s in scores.items():
            score_summary += f"- {s.get('label', key.title())}: {s.get('value')}/{s.get('max')}\n"
    elif analysis_type == 'bowling':
        score_summary = f"Bowling Style: {sub_type}\n"
        # Delivery scores
        score_summary += "Delivery Metrics:\n"
        for key, d in scores.get('delivery', {}).items():
            score_summary += f"- {d.get('label', key.title())}: {d.get('value')}/{d.get('max')} ({d.get('desc', '')})\n"
        # Action scores
        score_summary += "Body Action Scores:\n"
        for key, val in scores.get('action', {}).items():
            score_summary += f"- {key.replace('_', ' ').title()}: {val}/10\n"

    # Define system instructions / prompt
    prompt = (
        f"You are an expert AI Cricket Coach and Biomechanical Analyst.\n"
        f"Analyze the following performance scorecard details and generate 3 to 4 customized, professional, "
        f"and highly encouraging coaching tips. Focus on the lowest-scoring areas and provide practical biomechanical "
        f"adjustments the player should make to improve their technique.\n\n"
        f"Here are the player's metrics:\n"
        f"{score_summary}\n"
        f"Format requirements:\n"
        f"Return ONLY a valid JSON array of strings containing the feedback items (no other text, explanation, or markdown block). "
        f"Ensure there are no backticks or markdown formatting. E.g. [\"Tip 1\", \"Tip 2\", \"Tip 3\"]"
    )

    try:
        if gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{
                    "parts": [{"text": prompt}]
                }]
            }
            print("[LLM Feedback] Calling Gemini API...")
            response = requests.post(url, headers=headers, json=payload, timeout=12)
            if response.status_code == 200:
                resp_json = response.json()
                text = resp_json['candidates'][0]['content']['parts'][0]['text']
                return parse_llm_json_array(text)
            else:
                print(f"[LLM Feedback] Gemini API failed with status code {response.status_code}: {response.text}")
                
        if openai_key:
            # Fallback to OpenAI if Gemini is not set or failed
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}"
            }
            payload = {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "You are a cricket biomechanics coach. You output ONLY valid JSON arrays of strings."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.4
            }
            print("[LLM Feedback] Calling OpenAI API...")
            response = requests.post(url, headers=headers, json=payload, timeout=12)
            if response.status_code == 200:
                resp_json = response.json()
                text = resp_json['choices'][0]['message']['content']
                return parse_llm_json_array(text)
            else:
                print(f"[LLM Feedback] OpenAI API failed with status code {response.status_code}: {response.text}")

    except Exception as e:
        print(f"[LLM Feedback] Error calling LLM APIs: {e}")
        
    return None

def parse_llm_json_array(text):
    """Robustly parse a JSON array of strings from the LLM's response text."""
    if not text:
        return None
    cleaned = text.strip()
    
    # Strip markdown code blocks if the LLM wrapped it in ```json or ```
    cleaned = re.sub(r'^```json\s*', '', cleaned)
    cleaned = re.sub(r'^```\s*', '', cleaned)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    cleaned = cleaned.strip()
    
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            # Clean elements
            return [str(item).strip() for item in data if item]
    except Exception as e:
        print(f"[LLM Feedback] Failed to parse JSON array from LLM. Raw text was: {text}. Error: {e}")
        
    # Regex fallback if JSON parsing fails: extract strings inside quotes in square brackets
    try:
        matches = re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', cleaned)
        if matches:
            return [m.replace('\\"', '"') for m in matches]
    except Exception:
        pass
        
    return None
