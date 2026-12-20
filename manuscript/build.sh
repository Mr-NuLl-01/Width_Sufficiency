#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Rebuilds of this version share PDF creation metadata across directories.
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797724800}"
export FORCE_SOURCE_DATE=1
if ! command -v xelatex >/dev/null; then
  printf '%s\n' 'Install XeLaTeX and the packages listed in main.tex.' >&2
  exit 1
fi
if ! kpsewhich article.cls >/dev/null || ! kpsewhich xelatex.fmt >/dev/null; then
  # Optional local workaround for an installation with resources but no ls-R or format.
  mkdir -p .local_tex
  export TEXMF='{./.local_tex,/usr/share/texmf,/usr/share/texlive/texmf-dist}'
  export MISCFONTS='/usr/share/texlive/texmf-dist/fonts/misc//:'
  if [ ! -s .local_tex/xelatex.fmt ]; then
    (
      cd .local_tex
      [ -f language.dat ] || printf 'english hyphen.tex\n' > language.dat
      xelatex -ini -interaction=nonstopmode -halt-on-error -jobname=xelatex \
        -progname=xelatex -etex xelatex.ini > format.log
    )
  fi
  export TEXFORMATS='./.local_tex:'
fi
for i in 1 2 3; do
  xelatex -interaction=nonstopmode -halt-on-error main.tex > build.log || {
    tail -50 build.log >&2; exit 1
  }
done
printf 'Built %s\n' main.pdf

