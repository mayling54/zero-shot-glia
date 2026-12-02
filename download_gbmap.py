import os, sys, cellxgene_census, s3fs
DS, V, path = "c888b684-6c51-431f-972a-6c963044cef0", "2024-07-01", sys.argv[1]
loc = cellxgene_census.get_source_h5ad_uri(DS, census_version=V)
kw = {"region_name": loc["s3_region"]} if loc.get("s3_region") else {}
size = s3fs.S3FileSystem(anon=True, client_kwargs=kw).info(loc["uri"])["size"]
if os.path.exists(path) and os.path.getsize(path) == size:
    print(f"[download] already complete: {size/1e9:.2f} GB"); sys.exit(0)
if os.path.exists(path):
    os.remove(path)
print(f"[download] fetching {size/1e9:.2f} GB from {loc['uri']}")
cellxgene_census.download_source_h5ad(DS, to_path=path, census_version=V)
ok = os.path.getsize(path) == size
print(f"[download] {'PASS' if ok else 'FAIL: size mismatch'}: {os.path.getsize(path)/1e9:.2f} GB")
sys.exit(0 if ok else 1)
