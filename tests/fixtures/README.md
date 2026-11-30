# Test fixtures

Every file under `tests/fixtures/` is synthetic and written for the test suite. The tweets, reviews, news and report text, prices, product records, and vulnerability records are invented. They contain no data from the third-party sources named in the task datasheets.

- Vulnerability identifiers use the form `CVE-0000-<year><number>`. The year field `0000` is not assigned to any real CVE, so no fixture record refers to a real vulnerability or product. A few prompt tests use `CVE-2099-<number>`, a future year that is likewise unassigned. The source identifier is `nvd@example.test`.
- Amazon product identifiers are placeholders such as `A01` and `B0FAKE0001`.
- Prices are generated sequences. In `stocknet/price/raw/AAPL.csv` the `Close` and `Adj Close` columns differ on 2014-02-17 so that the adjusted-close test can tell the two apart.
