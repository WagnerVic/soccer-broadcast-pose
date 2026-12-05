#!/usr/bin/env bash
# Põe o clone num ref fixo da campanha (tag, de preferência) e recusa código sem a base.
#
# A campanha roda sempre o mesmo código: se a branch andar no meio dela, muda um comando ou um
# script, e a retomada refaz passos ou mistura versões. Por isso o clone fica destacado no
# commit do ref, e não segue a branch.
#
# A base é o commit que grava as assinaturas da retomada (fingerprints.json). Sem ele, toda
# sessão nova refaz a rodada inteira.
#
# Uso (dentro do clone): bash scripts/colab/checkout_ref.sh <tag ou branch>
set -euo pipefail

# O checkout troca este arquivo no disco; o bash lê o script aos poucos, então o corpo fica
# numa função, lida inteira antes de rodar.
main() {
    local sha kind
    REF="${1:?uso: checkout_ref.sh <tag ou branch>}"
    BASE_COMMIT="${BASE_COMMIT:-db296008a49730d3925acc740913aaa954659857}"

    # Tags com + : uma tag movida no remoto aparece aqui, e o campanha.json acusa a troca.
    git fetch -q --force origin "+refs/tags/*:refs/tags/*" "+refs/heads/*:refs/remotes/origin/*"
    if sha=$(git rev-parse -q --verify "refs/tags/$REF^{commit}"); then
        kind=tag
    elif sha=$(git rev-parse -q --verify "refs/remotes/origin/$REF^{commit}"); then
        kind=branch
        echo "[checkout] AVISO: $REF é branch, não tag; serve para teste, não para a campanha"
    else
        echo "ERRO: $REF não é tag nem branch em origin"
        exit 2
    fi
    git checkout -q --detach "$sha"
    if ! git merge-base --is-ancestor "$BASE_COMMIT" HEAD 2>/dev/null; then
        echo "ERRO: $REF ($sha) não contém $BASE_COMMIT, que grava as assinaturas da retomada"
        exit 2
    fi
    echo "[checkout] $kind $REF @ $(git rev-parse --short HEAD)"
}

main "$@"
