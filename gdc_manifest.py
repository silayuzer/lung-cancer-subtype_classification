import requests, json

with open("tcia_all_patient_ids.txt") as f:
    patient_ids = [line.strip() for line in f if line.strip()]

filters = {
    "op": "and",
    "content": [
        {"op": "in", "content": {"field": "cases.submitter_id", "value": patient_ids}},
        {"op": "=",  "content": {"field": "data_type", "value": "Slide Image"}},
        {"op": "=",  "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}}
    ]
}

response = requests.get(
    "https://api.gdc.cancer.gov/files",
    params={"filters": json.dumps(filters),
            "fields": "file_id,file_name,file_size,cases.submitter_id,md5sum",
            "size": "500", "format": "JSON"},
    timeout=30,
)
response.raise_for_status()

files = response.json().get("data", {}).get("hits", [])

# Boyut dağılımını göster
sizes = sorted([f["file_size"]/1e9 for f in files])
print(f"Min: {min(sizes):.2f} GB")
print(f"Max: {max(sizes):.2f} GB")
print(f"Ortalama: {sum(sizes)/len(sizes):.2f} GB")
print(f"\nBoyut dağılımı:")
print(f"  < 0.5 GB : {sum(1 for s in sizes if s < 0.5)} dosya")
print(f"  0.5-1 GB : {sum(1 for s in sizes if 0.5 <= s < 1)} dosya")
print(f"  1-2 GB   : {sum(1 for s in sizes if 1 <= s < 2)} dosya")
print(f"  > 2 GB   : {sum(1 for s in sizes if s >= 2)} dosya")

# Her hasta için EN KÜÇÜK WSI seç
selected_small = {}
for f in files:
    case_id = f["cases"][0]["submitter_id"]
    if case_id not in selected_small or f["file_size"] < selected_small[case_id]["file_size"]:
        selected_small[case_id] = f

small_gb = sum(f["file_size"] for f in selected_small.values()) / 1e9
print(f"\nEn küçük WSI seçilirse: {small_gb:.2f} GB")

# Manifest kaydet (küçük versiyonu)
with open("gdc_wsi_manifest_small.txt", "w") as f:
    f.write("id\tfilename\tmd5\tsize\tstate\n")
    for wsi in selected_small.values():
        f.write(f"{wsi['file_id']}\t{wsi['file_name']}\t{wsi.get('md5sum','')}\t{wsi['file_size']}\treleased\n")

print("✅ gdc_wsi_manifest_small.txt hazır!")