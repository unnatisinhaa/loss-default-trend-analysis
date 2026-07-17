# Dataset

This project uses the **UCI Default of Credit Card Clients** dataset (30,000 accounts).

The raw data is **not committed** to keep the repository lightweight. Download it as follows:

## Download

1. Go to <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
2. Download the ZIP and extract the Excel file.
3. Place it in this `data/` folder, renamed to `default_credit.xls`:

```
data/default_credit.xls
```

Alternatively, from the command line:

```bash
curl -L -o credit.zip "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
unzip credit.zip
mv "default of credit card clients.xls" data/default_credit.xls
```

The file is a legacy `.xls` workbook with a two-row header (the loader reads it with `header=1`).

## Citation

Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive
accuracy of probability of default of credit card clients.* Expert Systems with Applications,
36(2), 2473–2480.
