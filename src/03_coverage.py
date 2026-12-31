"""MCCD Table 1: registered and certified deaths by state (three-year windows in each report)."""
import fitz,re,sys
D='meta_suicide_reconciliation_india/data/raw/SRS Cause of death/Annual_Report_on_MCCD_%d.pdf'
for y in (2016,2019,2022,2024):
    t=fitz.open(D%y if y<2024 else 'data_raw/downloads_2026_11/mccd_2024.pdf')
    for i in range(len(t)//5,len(t)):
        x=re.sub(r'\s+',' ',t[i].get_text())
        if re.search(r'(?i)TABLE 1 ?[:-]',x) and 'Andhra' in x and len(re.findall(r'\d{5,}',x))>40: print('##',y,i+1,x[:4200]); print()
