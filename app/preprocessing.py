import pandas as pd
from sklearn.preprocessing import RobustScaler
from app.db import NUM

CAT = ["Spectral_Class", "Variable_Star", "Star_Color", "Constellation"]
SPECTRAL = {"O": 0, "B": 1, "A": 2, "F": 3, "G": 4, "K": 5, "M": 6}
FEATURES = NUM + ["Spectral_Class_Encoded", "Variable_Star_Encoded",
                  "Star_Color_Encoded", "Constellation_Encoded"]


class StarPreprocessor:
    def fit(self, df):
        self.medians = df[NUM].median().to_dict()
        self.modes = {c: df[c].mode()[0] for c in CAT}
        self.color_map = {v: i for i, v in enumerate(sorted(df["Star_Color"].astype(str).unique()))}
        self.const_map = {v: i for i, v in enumerate(sorted(df["Constellation"].astype(str).unique()))}
        self.scaler = RobustScaler().fit(df[NUM])
        return self

    def transform(self, df):
        d = df.copy()
        d[NUM] = d[NUM].apply(pd.to_numeric, errors="coerce").fillna(self.medians)
        for c in CAT:
            d[c] = d[c].fillna(self.modes[c]).astype(str)
        X = pd.DataFrame(self.scaler.transform(d[NUM]), columns=NUM, index=d.index)
        X["Spectral_Class_Encoded"] = d["Spectral_Class"].map(SPECTRAL).fillna(-1).astype(int)
        X["Variable_Star_Encoded"] = (d["Variable_Star"] == "Yes").astype(int)
        X["Star_Color_Encoded"] = d["Star_Color"].map(self.color_map).fillna(-1).astype(int)
        X["Constellation_Encoded"] = d["Constellation"].map(self.const_map).fillna(-1).astype(int)
        return X[FEATURES]