# Dual-Licensing Strategy, Anti-Splitting Threat Model & Compliance Playbook

> **Important Legal Notice:** This document explains the commercial IP architecture behind [`LICENSE`](../LICENSE) (`SS-SAPL v1.0`), [`LICENSE-COMMERCIAL.md`](../LICENSE-COMMERCIAL.md) (`SS-CRL v1.0`), and [`CLA.md`](../CLA.md) (`SS-CLA v1.0`). It is an engineering and legal-structure blueprint, **not formal legal advice**. Before invoicing commercial royalties, sending demand notices, or initiating litigation, have a licensed intellectual property attorney in your governing jurisdiction review and localize all three legal instruments.

---

## 1. Strategic Objective: Maximum Adoption Below \$1M, Unbreakable 10% Royalty Above \$1M

Modern frontier infrastructure projects face a well-known failure mode: permissive OSI licenses (MIT / Apache-2.0) hand billion-dollar inference providers and frontier model labs a free multi-year engineering moat, while naive single-entity revenue caps ("free if your company makes under \$1M") are trivially defeated by spinning up multiple LLCs, shell subsidiaries, brother-sister entities, or offshore API resellers each capped at \$999,999.

**Spectral-Stream-CPP** solves this with a transparent **Source-Available Dual-License Architecture**:

| Tier | License Instrument | Who Qualifies | Royalty | Rights |
| :--- | :--- | :--- | :---: | :--- |
| **Community / Indie / Research** | [`LICENSE`](../LICENSE) (`SS-SAPL v1.0`) | Individuals, academic labs, non-profits, and Commercial Entities whose **Aggregated Group ARR** is strictly `<= $1,000,000 USD` AND who are not acting as a pass-through for an above-threshold beneficiary | **\$0** | Full source visibility, build, modify, deploy locally or commercially under \$1M cap |
| **Enterprise / Commercial Provider** | [`LICENSE-COMMERCIAL.md`](../LICENSE-COMMERCIAL.md) (`SS-CRL v1.0`) | Any **Inference Provider** or **Model Lab** (or Corporate Umbrella / Acting-in-Concert Group) with **Aggregated Group ARR > \$1,000,000 USD** | **10.0% of Aggregated Covered Gross Revenue / ARR** (no COGS/GPU deductions) | Commercial deployment, hosted inference, model compression/baking, commercial distribution of Covered Artifacts |
| **Inbound Contributions** | [`CLA.md`](../CLA.md) (`SS-CLA v1.0`) | Every external contributor submitting PRs, patches, or shaders | N/A | Grants Licensor perpetual worldwide right to dual-license & commercially relicense contributions (maintaining 100% clean copyright chain) |

### Honest Positioning Rule (Zero "Open Source" Misrepresentation)
Because `SS-SAPL v1.0` imposes field-of-use and revenue thresholds, it is **Source-Available**, **not** OSI-approved "Open Source." Never label the repository "MIT", "Apache-2.0", or "OSI Open Source" in marketing copy or package manifests — calling a revenue-capped license "Open Source" creates false-advertising risk and invites unnecessary hostility, whereas **Source-Available Dual-Licensed** (the exact category used by Redis/RSAL, HashiCorp/BSL, CockroachDB, MongoDB/SSPL, and Unreal Engine) is standard, legally clean, and widely understood by developers and enterprise procurement teams.

---

## 2. Anti-Splitting Threat Model Matrix (7-Layer Corporate Aggregation)

The core threat model is an operator trying to evade the **\$1,000,000 USD ARR** trigger and **10% gross revenue royalty** by fragmenting revenue across multiple legal wrappers (e.g., ten LLCs each earning \$999,999 = \$9.999M total). Every known corporate evasion vector is explicitly mapped to an enforcing clause in [`LICENSE`](../LICENSE) and [`LICENSE-COMMERCIAL.md`](../LICENSE-COMMERCIAL.md):

| # | Evasion Vector ("How They Try to Cheat") | Counter-Clause in `SS-SAPL v1.0` (`LICENSE`) | Counter-Clause in `SS-CRL v1.0` (`LICENSE-COMMERCIAL.md`) | Statutory / Precedent Anchor |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Multi-LLC Shell Splitting** (creating 5 LLCs each making \$999,999 under one founder or holding co.) | **§2.2(b) Brother-Sister Controlled Group** (`>=50%` identical ownership by `<=5` individuals/trusts) + **§2.2(a) Affiliate (`>=25%` equity/voting/economic)** | **§2.2 Joint & Several Liability** across every entity in the Aggregated Group | U.S. IRC §1563(a)(2) Controlled Group attribution |
| **2** | **49% / 49% / 2% Minority Equity Split** (staying below 50% per shell to dodge standard "Affiliate" defs) | **§2.2(a) `>=25%` Threshold** (direct or indirect equity, voting, profit-share, or convertible/SAFE/warrant rights) | **§2.1 & §3.1** full consolidated revenue aggregation | FinCEN CDD Rule (31 CFR §1010.230) & EU AMLD `25%` UBO standard |
| **3** | **Spouse / Family / Offshore Trust / Nominee Fronting** (putting LLC #2 in a relative's or trust's name) | **§2.2(c) UBO & Family/Trust/Fund Attribution** (aggregates spouses, domestic partners, lineal relatives, trusts, SPVs, and common VC/PE funds) | **§6.2 Willful Concealment (`2x` liquidated damages)** + piercing corporate attribution | IRC §1563(e) constructive ownership + FinCEN beneficial ownership |
| **4** | **Acting-in-Concert / Shared Infra** (legally separate LLCs sharing Git repos, API gateway, Stripe/billing routing, GPUs, or team) | **§2.2(d) Acting-in-Concert Catch-All** (any entities coordinating infra, routing, billing, models, codebases, or personnel to stay under \$1M) | **§1.2 & §2.2** treats entire coordinated cluster as a single Licensee | Securities Exchange Act §13(d)(3) "group" standard |
| **5** | **Sub-\$1M Contractor / Offline Baking Pass-Through** (a \$100M lab hires a \$50K contractor to bake `.sstr` files and delivers the output) | **§2.2(e) Upstream Beneficiary / White-Label** + **§2.4 Covered Artifacts** (`.sstr`, `.engram.slab`, `.slop`, compiled binaries & weights baked by the engine inherit the commercial trigger!) | **§1.3 & §3.1** royalties attach to the upstream beneficiary's gross revenue | Derived-artifact licensing + anti-conduit doctrine |
| **6** | **Cloud-Credit / Token / Hardware-Bundling Revenue Hiding** (giving "free" inference bundled into \$5M GPU leases, SaaS tiers, or crypto tokens) | **§2.3 Gross Revenue & Non-Arm's-Length Imputation** (counts fair market value of bundled, bartered, token, or inter-company services) | **§3.2 Zero COGS / Cloud / GPU Deductions** + ASC 606 / IFRS 15 gross recognition | Unreal Engine EULA gross-revenue discipline + ASC 606 |
| **7** | **Using the Code Illegally Without Signing `SS-CRL`** (silent production deployment hoping never to be caught) | **§4 Automatic Termination** (immediate revocation of all copyright/patent rights upon breach) + **§5 Retroactive 10% Clawback + 1.5%/mo Interest** | **§6 Independent CPA Audit (2x/yr)** with **`>=5%` fee-shifting** + `2x` willful concealment damages | Copyright Act 17 U.S.C. §504 statutory damages & disgorgement |

---

## 3. Why `CLA.md` Is Mandatory for Dual-Licensing

A dual license is **legally unenforceable** if outside contributors merge code without transferring commercial relicensing rights:
- Without a CLA, each outside contributor retains copyright over their lines of code. If you later sell a `SS-CRL v1.0` commercial license (or issue a custom enterprise agreement) to a \$50M inference provider, an unsigned contributor could block licensing or claim infringement.
- [`CLA.md`](../CLA.md) (`SS-CLA v1.0`) solves this by requiring every PR to include `Signed-off-by:` + `CLA-Accepted: SS-CLA-1.0`, granting the Licensor a perpetual, irrevocable, worldwide, sublicensable license (including commercial dual-licensing) while allowing contributors to retain ownership of their own code.
- **GitHub Enforcement:** Configure a GitHub branch-protection check (e.g., CLA Assistant or commit-trailer check) on `main` so zero commits land without `CLA-Accepted: SS-CLA-1.0`.

---

## 4. Practical Enforcement & Audit Playbook

A license is only as strong as your ability to detect unauthorized commercial use and prove infringement cleanly:

1. **Detection Surface:**
   - Monitor job postings, engineering blogs, benchmark tables, HuggingFace model cards, and API headers referencing `.sstr` (`SSTRv012`), `ESLB`, `SLOP`, `Sub-QAWM`, or `spectral-serve`.
   - Maintain an **Enterprise Commercial Registry** of licensed entities so public deployments can be cross-checked immediately.
2. **Evidence Preservation (Before Contacting a Violator):**
   - Capture timestamped archives (Wayback / cryptographic screenshots) of public API endpoints, model cards, pricing pages, funding announcements, and GitHub forks.
3. **Graduated Escalation Path:**
   - **Step 1 (Conversion Notice):** Friendly but firm commercial licensing notice citing `SS-SAPL v1.0 §3–§4` and offering a 15-day cure window to execute `SS-CRL v1.0` and remit retroactive royalties.
   - **Step 2 (CPA Audit & Controlled-Group Disclosure):** Demand officer-certified consolidated ARR disclosure across all Affiliates, Brother-Sister entities, and UBOs under `SS-CRL v1.0 §5–§6`.
   - **Step 3 (Copyright Infringement & Injunctive Relief):** Because `SS-SAPL v1.0 §4` terminates automatically upon breach, unlicensed commercial use is **copyright infringement** (enabling federal injunctive relief, statutory damages, and disgorgement of profits — far stronger leverage than simple breach of contract).

---

## 5. Pre-Enforcement Licensed IP Counsel Review Checklist

Before collecting commercial revenue or initiating legal enforcement, retain a specialized software-IP attorney to verify:
- [ ] **Governing Law & Venue:** Insert your exact legal entity name, registered address, state/country of incorporation, and arbitration/court venue into `LICENSE`, `LICENSE-COMMERCIAL.md`, and `CLA.md`.
- [ ] **Liquidated Damages Enforceability:** Confirm `2x` willful concealment liquidated damages (`SS-CRL v1.0 §6.2`) complies with local penalty-clause doctrine (e.g., Delaware / California / New York contract law).
- [ ] **Copyright Registration:** Register the v13.1 C++20 codebase with the U.S. Copyright Office (TX form) *prior* to infringement to unlock statutory damages and attorney's fees under 17 U.S.C. §412.
- [ ] **Provisional Patent Evaluation:** Evaluate filing provisional patents on novel core algorithms (`Sub-QAWM v2` joint `w1/w3` basis + Zipf-KKT water-filling, `ESLB v3` holographic Count-Sketch Engram slab, `USLA-v2` Floquet-Kuramoto loop adapter) before publishing any private-core implementations (see [`OPERATION_NEEDLE_BUBBLE.md`](OPERATION_NEEDLE_BUBBLE.md)).
- [ ] **Antitrust & Restraint-of-Trade Review:** Confirm the `Acting-in-Concert` and `Covered Artifacts` provisions remain cleanly within copyright/patent grant scope under applicable competition law.
