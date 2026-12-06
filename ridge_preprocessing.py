import re
import numpy as np
import pandas as pd

def etl_digits_feature(df):
    df = df.copy()
    clmns = ['mileage', 'engine', 'max_power']

    for clm in clmns:
        df[clm] = df[clm].astype('str').apply(lambda x: ''.join(re.findall(r"[0-9.,]", x)))
        df[clm] = df[clm].astype('str').apply(lambda x: 0 if x == '' else x).astype('float')

    return df

def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan

    value = value.lower().replace(",", "")

    numbers = re.findall(r"\d+(?:\.\d+)?", value)

    if len(numbers) < 2:
        return np.nan, np.nan

    torque = float(numbers[0])
    rpm = max(map(float, numbers[1:]))

    if "kgm" in value:
        torque *= 9.80665

    return torque, rpm


def preprocess_ridge(df, medians):
    df = etl_digits_feature(df)
    df[["torque", "max_torque_rpm"]] = pd.DataFrame(
        df["torque"].apply(parse_torque).tolist(), index=df.index,
        columns=["torque", "max_torque_rpm"],
    )
    df = df.fillna(medians)
    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)
    df["brand"] = df["name"].str.split().str[0]
    return df
