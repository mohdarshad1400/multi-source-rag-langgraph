# data/

Put source documents here, one folder per collection:

```
data/
├── hr_policies/
├── finance_reports/
└── product_docs/
```

The folder name is passed as `--collection` when ingesting. Everything in this folder
except this README is git-ignored, so documents are never committed.
