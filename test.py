import httpx, time
URL = "https://oversceptical-nonengrossingly-paula.ngrok-free.dev"
MODEL = "hf.co/Rohit-Katkar2003/mistral-7b-100steps-gguf:Q4_K_M"
H = {"ngrok-skip-browser-warning": "1"}

print(httpx.get(f"{URL}/", headers=H, timeout=15).text[:200])             # proxy alive?
print(httpx.get(f"{URL}/ollama/api/tags", headers=H, timeout=15).text[:300])  # ollama alive, model listed?

t = time.time()
r = httpx.post(f"{URL}/ollama/api/generate", headers=H, timeout=300,
               json={"model": MODEL, "prompt": "Say hi", "stream": False,
                     "options": {"num_predict": 10}})
print(round(time.time() - t, 1), "s", r.status_code, r.text[:300])