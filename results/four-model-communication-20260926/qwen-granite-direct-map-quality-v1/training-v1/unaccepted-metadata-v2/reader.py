import pathlib,json,os,stat,base64,sys,hashlib
root=pathlib.Path(sys.argv[1]);names=json.loads(sys.argv[2]);files={};identities={}
ident=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
for name in names:
 p=root/name
 if p.suffix not in ('.json','.jsonl','.log'):raise ValueError('metadata only')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  a=os.fstat(fd)
  if not stat.S_ISREG(a.st_mode):raise ValueError('regular metadata required')
  with os.fdopen(fd,'rb',closefd=False) as f:raw=f.read()
  b=os.fstat(fd)
 finally:os.close(fd)
 if ident(a)!=ident(b) or ident(b)!=ident(p.lstat()):raise ValueError('metadata changed')
 files[name]=base64.b64encode(raw).decode();identities[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat=list(ident(b)))
print(json.dumps(dict(schema='unaccepted-training-metadata-diagnostic/v1',accepted=False,tensor_files_read=0,tensor_files_hashed=0,files=files,identities=identities)))
