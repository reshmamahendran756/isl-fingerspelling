#!/usr/bin/env bash
# Safety check before a push: is anything tracked by git that must not be public?
#
#   bash scripts/safety_check.sh            # check the files git tracks now
#   bash scripts/safety_check.sh --history  # also check every commit in the history
#
# It looks for:
#   1. files over 50 MB (GitHub refuses them; ours should never be that big)
#   2. videos / audio / model weights / keypoint arrays (ISL-FS licence, CC BY-NC)
#   3. files under data/ other than the committed splits and names list
#   4. face images (face crops, thumbnails, demo screenshots, signer audit sheets)
#   5. API keys and tokens (Hugging Face, OpenAI, GitHub, AWS, Kaggle ...)
#   6. personal paths (/home/<user>/, /Users/<user>/) and e-mail addresses
# Exit code 0 = nothing found, 1 = something found (each finding is printed).
set -uo pipefail
cd "$(dirname "$0")/.."                       # repo root

FOUND=0
report() { echo "  ✗ $1"; FOUND=1; }

# Files that describe these patterns (allowed to mention them)
EXCLUDE=(':(exclude)scripts/safety_check.sh' ':(exclude)scripts/hooks/pre-commit'
         ':(exclude)CLAUDE.md' ':(exclude)CONTRIBUTING.md' ':(exclude).gitignore')
# Files under data/ that ARE meant to be committed
DATA_OK='^data/(splits/[^/]+\.(json|csv)|names\.txt|.*\.gitkeep)$'
MEDIA='\.(mp4|webm|avi|mov|mkv|y4m|wav|mp3|flac|pt|pth|ckpt|onnx|npz|npy|pkl|h5|safetensors)$'
FACES='(signer_faces|face_crops|thumbnails|overlays)/|^results/signer_labels/.*\.jpe?g$|^results/demo_tests/.*\.png$'
SECRETS='(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"key"\s*:\s*"[0-9a-f]{32}")'
PERSONAL='(/home/[a-z_][a-z0-9_-]*/|/Users/[A-Za-z][A-Za-z0-9_-]*/|[A-Za-z0-9._%+-]+@(gmail|yahoo|hotmail|outlook)\.com)'

check_tree() {   # $1 = a commit, or "INDEX" for the files git tracks now
  local rev="$1" files
  if [ "$rev" = INDEX ]; then files=$(git ls-files); else files=$(git ls-tree -r --name-only "$rev"); fi

  # 1. size
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    if [ "$rev" = INDEX ]; then size=$(git cat-file -s ":$f" 2>/dev/null || echo 0)
    else size=$(git cat-file -s "$rev:$f" 2>/dev/null || echo 0); fi
    [ "$size" -gt $((50*1024*1024)) ] && report "$rev: $f is $((size/1024/1024)) MB (> 50 MB)"
  done <<< "$files"

  # 2-4. file names
  echo "$files" | grep -iE "$MEDIA" | while read -r f; do echo "  ✗ $rev: media/weights file: $f"; done
  echo "$files" | grep -E '^data/' | grep -vE "$DATA_OK" | while read -r f; do echo "  ✗ $rev: data file: $f"; done
  echo "$files" | grep -iE "$FACES" | while read -r f; do echo "  ✗ $rev: possible face image: $f"; done
  if echo "$files" | grep -iE "$MEDIA" | grep -q . || echo "$files" | grep -E '^data/' | grep -vqE "$DATA_OK" \
     || echo "$files" | grep -iqE "$FACES"; then FOUND=1; fi

  # 5-6. contents (text files only: -I skips binaries)
  # (git grep: --cached must come before the pattern, a commit after it)
  local opt=() revs=()
  if [ "$rev" = INDEX ]; then opt=(--cached); else revs=("$rev"); fi
  local hits
  hits=$(git grep "${opt[@]}" -nIE "$SECRETS" "${revs[@]}" -- . "${EXCLUDE[@]}" 2>/dev/null)
  [ -n "$hits" ] && { echo "$hits" | cut -c1-160 | sed 's/^/  ✗ secret? /'; FOUND=1; }
  hits=$(git grep "${opt[@]}" -nIE "$PERSONAL" "${revs[@]}" -- . "${EXCLUDE[@]}" 2>/dev/null)
  [ -n "$hits" ] && { echo "$hits" | cut -c1-160 | sed 's/^/  ✗ personal path\/e-mail? /'; FOUND=1; }
}

echo "== Safety check: files tracked now"
check_tree INDEX

if [ "${1:-}" = "--history" ]; then
  echo "== Safety check: every commit in the history"
  # (findings are shown once per file + line, not once per commit)
  hist=$(for c in $(git rev-list --all); do check_tree "$c"; done 2>/dev/null \
         | sed -E 's/[0-9a-f]{40}://' | sort -u)
  hist+=$(git rev-list --objects --all | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \
    | awk '$1=="blob" && $2>50*1024*1024 {print "  ✗ history: " $3 " is " int($2/1048576) " MB"}')
  [ -n "$hist" ] && { echo "$hist"; FOUND=1; }
fi

if [ "$FOUND" -eq 0 ]; then echo "  ✓ nothing found"; exit 0; fi
echo "Fix: git rm --cached <file> (keeps it on disk), add it to .gitignore, commit."
echo "     If it is already in an old commit, ask before rewriting history (git filter-repo)."
exit 1
