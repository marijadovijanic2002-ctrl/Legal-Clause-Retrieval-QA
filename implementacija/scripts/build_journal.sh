#!/usr/bin/env bash
# Build the journal PDFs (main.pdf and title_page.pdf) locally, as a check; Overleaf stays the official build.
# From implementacija/:
#
#   bash scripts/build_journal.sh [label]
#
# The Springer Nature class needs LaTeX packages that the base TeX Live of this machine lacks
# (appendix, booktabs, multirow, sttools/cuted, threeparttable, wrapfig, xcolor). They are the
# unpacked CTAN zips in runs/latex_tools/texpkgs (outside git, set TEXPKGS for another place);
# with the Debian packages texlive-latex-recommended and texlive-latex-extra the folder is not needed.
# journal/ is copied to runs/latex_tools/build/<label> (default "latest", overwritten), so no build
# files land in journal/. The summary lists pages, LaTeX errors, undefined references and citations,
# red ??key?? and TODO markers left in the PDF, and the first page of every section and appendix.
# Known and harmless: "kvsetkeys Error: Undefined key `target-prefix'": the CTAN appendix package (v1.2d of
# 2026/12/12) sets hyperref's target-prefix key, which the hyperref of this TeX Live (v7.01o) does not know.
# It comes from the local package mix, not from the article, and the PDF is complete.
#
# Log: runs/journal-build-<YYYYmmdd>.log, appended line by line.
set -uo pipefail
cd "$(dirname "$0")/.."

LABEL="${1:-latest}"
TEXPKGS="$(realpath -m "${TEXPKGS:-runs/latex_tools/texpkgs}")"
BUILD="runs/latex_tools/build/$LABEL"
LOG="$(realpath -m "runs/journal-build-$(date +%Y%m%d).log")"

log() { echo "$*" | stdbuf -oL tee -a "$LOG"; }

GITINFO="commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- ../journal || echo ' + uncommitted changes in journal/')"
rm -rf "$BUILD"
mkdir -p "$BUILD"
cp -r ../journal/. "$BUILD"/
cd "$BUILD"
export TEXINPUTS=".:$TEXPKGS//:"

log ""
log "build '$LABEL' $(date -Is), $GITINFO, in $BUILD"
for doc in main title_page; do
  steps=("pdflatex -interaction=nonstopmode $doc.tex")
  [ "$doc" = main ] && steps+=("bibtex $doc")
  steps+=("pdflatex -interaction=nonstopmode $doc.tex" "pdflatex -interaction=nonstopmode $doc.tex")
  for step in "${steps[@]}"; do
    $step > step.out 2>&1
    rc=$?
    log "== $step: exit $rc; $(grep -oE 'Output written on [^ ]+ \([0-9]+ pages' step.out | tail -1)"
  done
  text="$(pdftotext "$doc.pdf" - 2>/dev/null)"
  log "$doc: errors $(grep -c '^!' "$doc.log") [$(grep '^!' "$doc.log" | sort -u | tr '\n' ' ')]," \
      "undefined references $(grep -c 'Reference .* undefined' "$doc.log")," \
      "undefined citations $(grep -c 'Citation .* undefined' "$doc.log")," \
      "??key?? $(grep -c '??' <<< "$text"), TODO $(grep -c 'TODO' <<< "$text")," \
      "overfull boxes $(grep -c 'Overfull' "$doc.log"), floats too large $(grep -c 'Float too large' "$doc.log")"
done
python3 - "$LOG" <<'EOF'
import re, sys
aux = open('main.aux', encoding='utf-8', errors='replace').read()
first = {}
for name, num, page in re.findall(r'\\newlabel\{((?:sec|app):[^}]*)\}\{\{([^}]*)\}\{(\d+)\}', aux):
    if '.' not in num and num not in first:
        first[num] = (name, int(page))
line = 'first pages: ' + ', '.join(f'{num} {name} p. {page}' for num, (name, page) in sorted(first.items(), key=lambda x: x[1][1]))
print(line)
open(sys.argv[1], 'a').write(line + '\n')
EOF
log "PDFs: $BUILD/main.pdf, $BUILD/title_page.pdf"
