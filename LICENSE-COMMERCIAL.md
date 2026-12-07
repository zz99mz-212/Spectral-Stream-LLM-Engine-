# Spectral-Stream Commercial Royalty License (SS-CRL v1.0)

**Applicable To:** All Inference Providers, Foundation Model Labs, Cloud/API Platforms, Hardware Vendors, and Aggregated Commercial Groups exceeding **$1,000,000 USD Annual Gross Revenue / ARR** (or otherwise excluded from the free tier under [LICENSE](LICENSE)).

> **IMPORTANT NOTICE:** This document defines the binding commercial baseline terms governing commercial deployments of **Spectral-Stream-CPP** and its **Covered Artifacts** (`.sstr`, `.engram.slab`, `.slop`, `QAW1`, `QWM1`, `LB2J`, `ESLB`, and derived weights). Before entering production, commercial licensees must execute a countersigned Order Form / Commercial License Agreement with Licensor incorporating these terms. *(Note: Review by qualified IP counsel in your operating jurisdiction is recommended prior to formal execution.)*

---

## 1. Commercial License Grant

Subject to timely payment of all Royalties and strict compliance with this Agreement, Licensor grants Licensee (including its declared **Aggregated Commercial Group** listed on the executed Order Form) a worldwide, non-exclusive, non-transferable (except in a permitted M&A transaction where the acquirer assumes all Aggregated Commercial Group obligations), revocable license to:

1. Compile, modify, integrate, and execute **Spectral-Stream-CPP** in production inference, offline baking, compression, healing, distillation, and model-serving infrastructure;
2. Generate, host, serve, and monetize **Covered Artifacts** (`.sstr`, `.engram.slab`, `.slop`, quantized weights, and derivative checkpoints); and
3. Receive a bounded patent license to Licensor's Essential Claims solely as embodied in unmodified or authorized builds of Spectral-Stream-CPP used in compliance with this Agreement.

---

## 2. Royalty Structure — The 10% Gross Revenue / ARR Cut

### 2.1 Standard Commercial Royalty Rate (`10.0%`)
For every calendar quarter during which Licensee or any member of its **Aggregated Commercial Group** uses the Software or any Covered Artifacts in commercial operations, Licensee shall pay Licensor a recurring royalty equal to:

$$\text{Quarterly Royalty} = \mathbf{10.0\%} \times \text{Aggregated Covered Gross Revenue}_{\text{quarter}}$$

where **Aggregated Covered Gross Revenue** equals the **entire gross revenue** (calculated on an accrual basis under US GAAP/IFRS, **zero deductions** for GPU rentals, cloud bills, electricity, bandwidth, token-provider costs, payment processing, taxes, discounts, or intercompany rebates) realized by **ALL entities in the Aggregated Commercial Group** from:
- AI / LLM API calls, token metering, batch inference, embeddings, or hosted endpoints powered in whole or in part by the Software or Covered Artifacts;
- SaaS subscriptions, enterprise licenses, seat fees, or consumption tiers whose AI features are served, accelerated, or compressed using the Software or Covered Artifacts;
- Licensing, sale, API monetization, or enterprise support of models or weights compressed, calibrated, baked, healed, or distilled using the Software;
- Hardware appliances, edge devices, or bundled GPU/server offerings incorporating the Software or Covered Artifacts (measured on the AI/software-attributed gross price, or if unbundled price does not exist, imputed at fair-market standalone SaaS/API value); and
- Any indirect, white-label, OEM, or reseller monetization of the above.

### 2.2 No Threshold-Splitting Deductions ("First-Dollar Once Over `$1M`")
Once the Aggregated Commercial Group exceeds `$1,000,000 USD` in Annual Gross Revenue / ARR:
- The `10.0%` commercial royalty applies across the **entire Aggregated Commercial Group** as a single unified economic unit — **never** per-subsidiary, per-LLC, per-model, or per-product exclusion floors!
- Spinning up `N` separate LLCs, Delaware shells, regional entities, or product subsidiaries each capped at `$999,999` creates **ZERO** `$1,000,000` exemptions and triggers immediate **Section 3 Anti-Avoidance Remedies**.

### 2.3 Anti-Shifting & Arm's-Length Imputation
- **No Revenue Shifting:** Licensee may not shift inference billing into "infrastructure," "consulting," "hardware," or "platform" line items inside an Affiliate to artificially shrink Covered Gross Revenue. Where bundled with non-AI products, Covered Gross Revenue is allocated proportionally by standalone selling price (ASC 606 / IFRS 15) and **never less than 50%** of any bundle whose primary advertised capability is AI inference or model access.
- **Imputed Fair-Market Value:** Any free, discounted, barter, cloud-credit, or intercompany transfer of inference capacity or Covered Artifacts to an Affiliate, investor, or strategic partner is valued at the **highest arm's-length commercial rate** charged to unrelated enterprise customers.

---

## 3. Ironclad Corporate Aggregation (Incorporating `LICENSE` Section 3)

All seven anti-splitting aggregation rules from [LICENSE Section 3](LICENSE) are incorporated herein in full, covering:
1. **Parents, Subsidiaries & Affiliates (`>= 25%` diluted voting or economic interest)**;
2. **Brother–Sister Controlled Groups** (5 or fewer common owners/founders/funds holding `>= 50%` across distinct entities);
3. **Ultimate Beneficial Ownership (UBO) & Family/Trust/GP-Fund Attribution**;
4. **Linked & Acting-in-Concert Entities** (shared clusters, routers, `.sstr`/`.slop` builds, personnel, billing, or coordinated customer splitting);
5. **Upstream Beneficiary / Contractor / White-Label Pass-Throughs**;
6. **Successor, Spin-Off, and Acquirer Continuity** (acquiring or spinning off a business unit using the Software automatically binds the full acquiring/combined Aggregated Commercial Group); and
7. **Joint and Several Liability:** Every entity within an Aggregated Commercial Group that uses the Software, hosts Covered Artifacts, or receives Covered Gross Revenue is **jointly and severally liable** for the full `10.0%` Royalty, audit costs, and clawback amounts.

---

## 4. Reporting, Payment & Independent CPA Audit Rights

### 4.1 Quarterly Reporting & Payment
- Within **thirty (30) calendar days** after the end of each calendar quarter, Licensee shall deliver:
  1. An **Officer-Certified Royalty Statement** (signed by CFO or CEO) itemizing Aggregated Covered Gross Revenue across **every entity** in the Aggregated Commercial Group, complete with an updated Schedule of Affiliates & UBOs (`>= 25%`); and
  2. Wire transfer payment in USD of the `10.0%` Quarterly Royalty.
- Overdue payments accrue compound interest at **`1.5%` per month (`18%` APR)** or the maximum lawful rate.

### 4.2 Independent Audit & Fee-Shifting
- Licensor may, up to **twice per calendar year** (and additionally at any time upon reasonable evidence of evasion or entity splitting) upon **ten (10) business days' written notice**, engage an independent Certified Public Accountant (CPA) or forensic licensing auditor to inspect Licensee's and its Aggregated Commercial Group's books, general ledgers, cloud/API metering logs, cap tables / UBO registers, and `.sstr`/`.slop` deployment manifests.
- **Fee-Shifting Trigger (`>= 5%` Underreporting):** If any audit reveals an underpayment of **five percent (`5.0%`) or more** for any quarter, OR discovers **any undisclosed Affiliate, Brother–Sister entity, or Acting-in-Concert entity**, Licensee shall immediately pay:
  1. `100%` of the shortfall plus `1.5%/month` retroactive compound interest from the original due date;
  2. `100%` of Licensor's CPA, forensic, and legal audit fees; and
  3. If the underreporting or entity concealment was knowing or willful, **liquidated damages equal to `2×` the concealed royalty shortfall** (representing a reasonable pre-estimate of investigative, enforcement, and market-displacement harm, not a penalty), without waiving Licensor's right to terminate and seek statutory copyright damages and injunctive relief.

---

## 5. Enterprise Buyout / Custom Floor Options (By Written Order Form Only)

For hyperscalers, sovereign labs, or strategic partners preferring predictable budgeting over uncapped `10%` royalty metering, Licensor may (in Licensor's sole discretion) offer a custom negotiated **Enterprise Flat-Fee / Prepaid Minimum Annual Commitment** via a signed Order Form. Absent a signed Order Form, the **10.0% Aggregated Covered Gross Revenue / ARR** rate governs automatically and retroactively.

---

## 6. Term, Termination & Survival

- **Termination for Breach:** Licensor may terminate upon fifteen (15) days' written notice of non-payment or immediately upon willful evasion, undisclosed entity splitting, or refusal of a lawful Section 4.2 audit.
- **Post-Termination Obligations:** Immediately cease all use of the Software and Covered Artifacts, delete all copies and production builds, and provide an officer-signed Certificate of Destruction within ten (10) business days.
- **Survival:** Sections 2, 3, 4 (for 5 years post-termination), 6, and Governing Law survive termination.
