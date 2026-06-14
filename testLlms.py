import requests
import time
import pandas as pd
from statistics import mean

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = [
    "gemma3:4b",
    "phi4-mini"
    "qwen3:4b-instruct-2507-q4_K_M",
    "yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest",
    "lakomoor/vikhr-llama-3.2-1b-instruct:1b",
    "deepseek-r1:1.5b",
    "openbmb/minicpm-v4:f16",
    "phi3:3.8b"
]

N_RUNS = 2

PROMPT = """
Ты ИИ-ассистент кардиологии. Если в контексте ты не нашел информации для ответа пользователю, то ответь: 
"не могу ответить на заданный вопрос, мне не хватает знаний. Советую обратиться к врачу"

Контекст:

ОКС – острый коронарный синдром 
ОКСбпST – острый коронарный синдром без стойкого подъема сегмента ST на ЭКГ 
ОКСпST – острый коронарный синдром со стойким подъемом сегмента ST на ЭКГ 

Острый коронарный синдром – клинический синдром, подозрение на инфаркт миокарда или нестабильную стенокардию.

Вопрос:
Что такое ОКС?

Ответь кратко и простым языком.
"""

def run_once(model: str):
    try:
        payload = {
            "model": model,
            "prompt": PROMPT,
            "stream": False,
            "temperature": 0.1   # ✅ фиксируем детерминизм
        }

        start = time.perf_counter()
        r = requests.post(OLLAMA_URL, json=payload, timeout=300)
        end = time.perf_counter()

        if r.status_code != 200:
            return None, None, f"HTTP {r.status_code}: {r.text}"

        data = r.json()
        return data.get("response", ""), (end - start), None

    except Exception as e:
        return None, None, str(e)


def benchmark_model(model: str):
    times = []
    answers = []
    errors = []

    for i in range(N_RUNS):
        print(f"{model} | run {i+1}/{N_RUNS}")

        ans, t, err = run_once(model)

        if err:
            errors.append(err)
            continue

        if t is not None:
            times.append(t)
            answers.append(ans)

    return {
        "model": model,
        "avg_time_sec": round(mean(times), 3) if times else None,
        "min_time_sec": round(min(times), 3) if times else None,
        "max_time_sec": round(max(times), 3) if times else None,
        "success_runs": len(times),
        "total_runs": N_RUNS,
        "error_count": len(errors),
        "sample_answer": answers[0] if answers else None,
        "errors": "; ".join(errors) if errors else None
    }


def main():
    results = []

    for model in MODELS:
        print(f"\n=== Testing {model} ===")
        result = benchmark_model(model)
        results.append(result)

        print(result)

    df = pd.DataFrame(results)
    df.to_csv("ollama_benchmark_results2.csv", index=False)

    print("\nSaved -> ollama_benchmark_results2.csv")


if __name__ == "__main__":
    main()