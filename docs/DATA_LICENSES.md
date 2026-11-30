# Data licenses and source rights

The repository code and synthetic fixtures use the MIT license in [LICENSE](../LICENSE). This release provides input reconstruction scripts. Third-party corpora are staged locally under their source terms.

The repository includes archived per-seed Inventory regret and comparator values in
`tests/paper/fixtures/` for regression testing. Full evaluation outputs, extraction caches,
and model replies are generated locally.

The findings below consolidate source checks dated September 12, 14, and 15, 2026.

## Inventory Planning

The synthetic generator and its codebook are repository code. Their output follows the repository's MIT terms. The September 15 check identified no external corpus in those inputs.

## Fuel Purchase Timing: Time-MMD

Checks on September 12 and 15 found the dataset's ODC-By v1.0 statement in the [paper, Appendix V](https://papers.nips.cc/paper_files/paper/2024/file/8e7768122f3eeec6d77cd2b424b72413-Paper-Datasets_and_Benchmarks_Track.pdf) and the [paper and dataset statement](https://openreview.net/pdf?id=fuD0h4R1IL). The [repository](https://github.com/AdityaLab/Time-MMD) had no license file at the pinned commit recorded in the [task datasheet](../tasks/timemmd_energy/datasheet.md).

Attribution: Liu, Xu, Zhao, Kong, Kamarthi, Sasanur, Sharma, Cui, Wen, Zhang, and Prakash, "Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis" ([arXiv:2406.08627](https://arxiv.org/abs/2406.08627)), NeurIPS 2024 Datasets and Benchmarks Track.

[ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) requires attribution and preserves separate rights in contributed contents. The paper's CC BY 4.0 license covers the paper. Search-result text remains subject to its source terms.

## Retail Assortment: Amazon Reviews 2023

Checks on September 12 and 15 found no corpus license or redistribution grant on the [project introduction](https://amazon-reviews-2023.github.io/main.html). The [dataset card](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/raw/main/README.md) had no license field. The site includes a copyright notice and citation request. Cite the dataset paper when using the data.

The [processing-code repository](https://github.com/hyp1231/AmazonReviews2023) has an MIT license for its code. This does not license the user-written reviews collected from Amazon. Corpus redistribution permission remains unestablished.

## Stock Portfolio: StockNet

Checks on September 12 and 15 found an [MIT license](https://github.com/yumoxu/stocknet-dataset/blob/master/LICENSE) in the [StockNet repository](https://github.com/yumoxu/stocknet-dataset). The license text reads "Copyright (c) 2018 Yumo Xu". Preserve the upstream copyright and license when redistributing covered code. The README describes tweets and Yahoo Finance prices. Repository licensing does not settle rights to that platform content.

X's [Developer Policy](https://docs.x.com/developer-terms/policy), [content redistribution policy](https://docs.x.com/developer-terms/policy#content-redistribution), and [redistribution guidance](https://docs.x.com/developer-terms/restricted-use-cases) restrict content sharing and describe identifier-based options under stated conditions. Tweet bodies and price data require their applicable source terms.

## Patch Prioritization: CISA KEV and FIRST EPSS

The CISA Known Exploited Vulnerabilities (KEV) [license](https://github.com/cisagov/kev-data/blob/develop/LICENSE) states CC0-1.0. The [repository README](https://github.com/cisagov/kev-data) applies that license to the canonical CISA copy as well. The retained task datasheets carry this finding without a separate check date. CC0 does not impose an attribution requirement.

The [FIRST EPSS FAQ](https://www.first.org/epss/faq) describes free CSV and API access and requests attribution in publications and products. The retained task finding supplies no license identifier or separate redistribution grant. Preserve that attribution request when using EPSS.

## Patch Prioritization: NVD, NIST, and CVE

The September 15 review consulted the NIST data policy. The policy asks users to acknowledge NIST when distributing covered non-SRD works and to record the date and nature of modifications. A separate section describes when NIST can make data produced under a grant, contract, or other award available. [NIST data policy](https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications)

The [October 2005 NIST bulletin, page 2](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150396) records the historical statement that NVD information was available without licensing restrictions and requests credit. The [NVD CVE FAQ](https://nvd.nist.gov/general/FAQ-Sections/CVE-FAQs) identifies CVE descriptions and reference links as contributed CVE List material, outside NVD's direct control.

The September 14 checks connected the downloadable records to the controlling terms through the [CVE List V5 README](https://github.com/CVEProject/cvelistV5#cve-list-v5) and its [terms link](https://www.cve.org/Legal/TermsOfUse). Indexed [CVE Terms of Use](https://www.cve.org/legal/termsofuse) text described a MITRE grant allowing reuse, derivative works, and distribution, with MITRE's copyright designation and license reproduced in copies. The [CVE FAQ](https://www.cve.org/ResourcesSupport/FAQs) identifies public use under those terms and includes a modification qualification.

Direct CVE terms retrieval on September 14 returned JavaScript placeholders. The [NVD general FAQ](https://nvd.nist.gov/general/faq), [developer entry point](https://nvd.nist.gov/developers/start-here), [API terms](https://nvd.nist.gov/developers/terms-of-use), and [legal disclaimer](https://nvd.nist.gov/general/legal-disclaimer) did not yield readable bodies in those checks. Complete current CVE terms and the terms for combined NVD exports remain unverified. Any derived export must distinguish NIST enrichment from contributed CVE content and preserve the applicable notices.

## Extractor model: Qwen2.5-3B

The default local extractor model is Qwen2.5-3B (`qwen2.5:3b` in Ollama). Its [model card](https://huggingface.co/Qwen/Qwen2.5-3B) lists the Qwen Research License ([license text](https://huggingface.co/Qwen/Qwen2.5-3B/blob/main/LICENSE)). The repository does not distribute weights. Other Qwen2.5 sizes carry their own licenses (for example, the 7B Instruct model is Apache 2.0).
