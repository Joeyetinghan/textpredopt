"""Data-source adapters shipped with TextPredOpt.

Adapter implementations are intentionally not imported eagerly: the legacy
``textpredopt.data`` compatibility modules may load one adapter while
another compatibility module is still being initialized.
"""
