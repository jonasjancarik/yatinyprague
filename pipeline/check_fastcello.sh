#!/bin/zsh
# Prints AVAILABLE or NOT YET plus evidence, for the FastCello LoRA.
# Counts as available only on a real release: a new handful/ repo on Hugging Face whose name
# suggests FastCello, or a Hugging Face link on the main page or the FastCello log page.
# (The page wording alone changes too often to rely on.)
models=$(curl -s --max-time 30 "https://huggingface.co/api/models?author=handful" | python3 -I -c "import json,sys;print(' '.join(m['id'] for m in json.load(sys.stdin)))" 2>/dev/null)
page=$(curl -sL --max-time 30 https://marceloeduardo.com/pixel-lora-training.html)
log=$(curl -sL --max-time 30 https://marceloeduardo.com/pixel-lora-training/log/fastcello.html)
hf_hit=$(echo "$models" | tr ' ' '\n' | grep -iE 'fast|cello|warm')
links=$(printf '%s\n%s' "$page" "$log" | grep -oiE 'href="https?://huggingface\.co/[^"]*"' | grep -viE 'mndf-pixel-(flux2-klein-4b|qwen-image-2\.1)|black-forest-labs' | sort -u | tr '\n' ' ')
waiting=$(echo "$log" | grep -c 'download comes after')
echo "handful models: $models"
echo "new Hugging Face links on the pages: ${links:-none}"
echo "log page still says the download comes later: $waiting"
if [ -n "$hf_hit" ] || [ -n "$links" ]; then echo "AVAILABLE $hf_hit $links"; else echo "NOT YET"; fi
