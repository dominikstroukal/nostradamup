#!/usr/bin/env python3
"""
Ověří, že web opravdu servíruje právě nasazenou prognózu.

PROČ TOHLE EXISTUJE
───────────────────
15. 12. 2026 job `forecast` spočítal prognózu a zacommitoval ji, ale
`deploy-pages` spadl na přechodné chybě Actions API. Výsledek: v repu byla
prognóza z 15. 12., na webu pořád ta ze 7. 12., a trvalo devět dní, než si
toho někdo všiml. Červený workflow sám o sobě nikoho neupozorní.

Zelené nasazení navíc neznamená, že web ukazuje nová čísla. Proto se
porovnává pole `meta.generated` v NASAZENÉM latest.json s tím, co leží
v repu. Je to stejná myšlenka jako registr vstupních řad, jen na výstupní
straně potrubí.

Pages po nasazení chvíli servírují z cache, takže se čeká a zkouší se to
opakovaně. Teprve když se do limitu neshodnou, je to chyba.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

URL = "https://dominikstroukal.github.io/nostradamup/data/latest.json"
REPO_JSON = "web/data/latest.json"

# V CI není stdout terminál a bufferoval by se po blocích, takže by během
# čekání nebylo vidět nic. Vypisuj po řádcích.
sys.stdout.reconfigure(line_buffering=True)

# Přes proměnné prostředí, ať se to dá rychle otestovat bez čekání.
POKUSU = int(os.environ.get("DEPLOY_CHECK_POKUSU", "10"))
PAUZA_S = int(os.environ.get("DEPLOY_CHECK_PAUZA", "20"))


def _nacti_zivy(url: str) -> dict:
    # Cache-buster v query i hlavičky, ať nedostaneme starou kopii z CDN.
    req = urllib.request.Request(
        f"{url}?t={int(time.time())}",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache",
                 "User-Agent": "nostradamup-deploy-check"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main() -> int:
    with open(REPO_JSON, encoding="utf-8") as f:
        ocekavano = json.load(f)["meta"]["generated"]

    print(f"V repu je prognóza generovaná {ocekavano}.")
    print(f"Čekám, až ji začne servírovat {URL}")

    posledni = None          # poslední datum, které web skutečně vrátil
    odpovedel = False         # dostali jsme vůbec někdy platnou odpověď?
    posledni_chyba = None
    for pokus in range(1, POKUSU + 1):
        try:
            ziva = _nacti_zivy(URL)["meta"]["generated"]
        except Exception as e:                      # síť, TLS, 404, rozbitý JSON
            posledni_chyba = e
            print(f"  pokus {pokus}/{POKUSU}: web neodpověděl ({e})")
        else:
            odpovedel = True
            posledni = ziva
            if ziva == ocekavano:
                print(f"  pokus {pokus}/{POKUSU}: web servíruje {ziva}")
                print("\nOK: web ukazuje právě nasazenou prognózu.")
                return 0
            print(f"  pokus {pokus}/{POKUSU}: web pořád servíruje {ziva}")
        if pokus < POKUSU:
            time.sleep(PAUZA_S)

    celkem_s = POKUSU * PAUZA_S
    minut = (f"{celkem_s // 60} minutách" if celkem_s >= 60
             else f"{celkem_s} sekundách")
    print()

    # Rozlišit "web je zastaralý" od "nepodařilo se mi ho načíst". Splácnout
    # obojí do jedné hlášky by znamenalo obvinit web ze zastaralosti i tehdy,
    # když jsme nedostali jedinou odpověď. Takový alarm lže.
    if not odpovedel:
        nadpis = "Nepodařilo se ověřit, co web ukazuje"
        print(f"CHYBA: {nadpis.lower()} ani po {minut}.")
        print(f"  poslední chyba: {posledni_chyba}")
        print(f"  v repu je:      {ocekavano}")
        print()
        print("Nasazení mohlo proběhnout správně, tohle o něm nic neříká.")
        print("Zkontroluj dostupnost webu a stav GitHub Pages.")
        detail = f"Web neodpověděl: `{posledni_chyba}`."
    else:
        nadpis = "Web neukazuje nasazenou prognózu"
        print(f"CHYBA: {nadpis.lower()} ani po {minut}.")
        print(f"  v repu:  {ocekavano}")
        print(f"  na webu: {posledni}")
        print()
        print("Nasazení prošlo jako zelené, a přesto se nezveřejnilo.")
        print("Zkus workflow spustit znovu (Actions → Run workflow); pokud to")
        print("padá opakovaně, podívej se na stav GitHub Pages.")
        detail = (f"V repu je `{ocekavano}`, web servíruje `{posledni}`.")

    souhrn = os.environ.get("GITHUB_STEP_SUMMARY")
    if souhrn:
        with open(souhrn, "a", encoding="utf-8") as f:
            f.write(f"### {nadpis}\n{detail}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
