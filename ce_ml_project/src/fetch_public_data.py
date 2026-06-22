from pathlib import Path
import wbgapi as wb
import pandas as pd
import requests


def fetch_world_bank_indicators_for_india(indicators, start=2015, end=2022, out_dir='data/raw'):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    results = {}
    for ind in indicators:
        try:
            df = wb.data.DataFrame(ind, economy='IND', time=range(start, end+1))
            out = p / f'wb_IND_{ind}.csv'
            df.to_csv(out)
            results[ind] = out
        except Exception as e:
            results[ind] = None
    return results


def fetch_data_gov_in_resource(resource_id, out_dir='data/raw'):
    # Example data.gov.in API: https://data.gov.in/node/{resource_id}/download
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    url = f'https://data.gov.in/node/{resource_id}/download'
    r = requests.get(url, timeout=20)
    if r.status_code == 200:
        out = p / f'datagov_{resource_id}.csv'
        out.write_bytes(r.content)
        return out
    raise RuntimeError(f'data.gov.in download failed: {r.status_code}')


if __name__ == '__main__':
    print('Example fetch: GDP per capita (NY.GDP.PCAP.CD)')
    try:
        fetch_world_bank_indicators_for_india(['NY.GDP.PCAP.CD'])
    except Exception as e:
        print('Failed:', e)
