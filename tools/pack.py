from inspectcore import *
from signing import digest,sig_msg,write_st,compress_zstd
from ignition.signing import load_key
def optimize(orig_dir,dest_dir):
    orig_core_path=orig_dir/'model.safetensors'
    signing_key_path=Path('config/development-signing-key.pem')

    if dest_dir.resolve().is_relative_to(orig_dir.resolve()):
        raise ValueError("Place the optimized core outside the raw core directory")
    dest_dir.mkdir(parents=True, exist_ok=False)
    for root, _dirs, files in os.walk(orig_dir):
        rel = Path(root).relative_to(orig_dir)
        (dest_dir / rel).mkdir(parents=True, exist_ok=True)
        for fn in files:
            if rel == Path(".") and fn == "model.safetensors":
                continue
            os.link(Path(root) / fn, dest_dir / rel / fn)

    with orig_core_path.open("rb") as fp:
        hlen = struct.unpack("<Q", fp.read(8))[0]
        h = json.loads(fp.read(hlen))
        pos = fp.tell()
        full_tail = fp.read()

    def get_key(k: str) -> bytes:
        a, b = h[k]["data_offsets"]
        return full_tail[a:b]

    m = c.ProtectedCore.FromString(get_key("flare.manifest"))
    locations = c.LocationSet.FromString(get_key("flare.locations"))
    loc_map = {x.payload_id: x for x in locations.locations}

    key = load_key(signing_key_path)
    pub = key.public_key()
    if digest(pub.public_bytes_raw()) != m.signer:
        raise RuntimeError(
            f"Signing key {signing_key_path} does not match core signer digest {m.signer.hex()}; "
            "pass the same development-signing-key.pem used during `ignition export`."
        )

    deploy = m.deployments[0]
    dep = c.DeploymentBody.FromString(deploy.body)
    core = c.CoreBody.FromString(m.core_body)

    def read_res(rank, rid: int) -> bytes:
        res = rank.resources[rid]
        loca = loc_map[res.stored.payload_id]
        with (orig_dir / loca.file).open("rb") as ff:
            h2 = json.loads(ff.read(int.from_bytes(ff.read(8), "little")))
            ff.seek(h2[loca.tensor]["data_offsets"][0] + res.stored.offset, 1)
            raw = ff.read(res.stored.nbytes)
        return decompress_zstd(raw, res.decoded_nbytes)

    def encoded(o) -> bytes:
        b = o.SerializeToString()
        return struct.pack("<I", len(b)) + b

    for sr in m.ranks:
        rank = c.RankBody.FromString(sr.body)
        changes: dict[int, bytes] = {}
        import subprocess
        cat=c.PreparedWeightCatalog.FromString(decompress_zstd(rank.compressed_prepared_weights.zstd,rank.compressed_prepared_weights.decoded_nbytes))
        allo=max(rank.allocations,key=lambda x:x.nbytes)
        vs={allo.address+v.offset:v for v in cat.views}
        def unpack(g):
            raw=read_res(rank,g.resource)
            ns=[];es=[];off=0
            for kind,amt,q in [(rt.Node,g.node_count,ns),(rt.Edge,g.edge_count,es)]:
                for _ in range(amt):
                    size=int.from_bytes(raw[off:off+4],'little')
                    q.append(kind.FromString(raw[off+4:off+4+size]))
                    off+=size+4
            assert off==len(raw)
            return ns,es
        def matched(n):
            if not n.HasField("kernel"):return
            k=n.kernel;f=rank.functions[k.function]
            if 'SmallNGemv' not in f.symbol:return
            addr=int.from_bytes(k.arguments[1].data[:8],'little')
            v=vs.get(addr)
            if not v or not (".attention[" in v.name or v.name=="weights.tree.lm_head.weight"):return
            m,K,wstride,N,sx,sw,vec,alpha=[int.from_bytes(a.data,"little") for a in k.arguments[4:]]
            if m not in (1,2,3,4) or K not in (2560,3072):return
            assert v.dtype=='bfloat16' and v.nbytes==2*K*N and v.nbytes%8192==0 and addr%128==0
            assert [K,1,1,2,1065353216]==[wstride,sx,sw,vec,alpha]
            assert list(k.grid)==[N,1,1] and list(k.block)==[128,1,1]
            assert f.symbol.count("tensorptrbf16")==4 and all(len(a.data)==16 for a in k.arguments[:4])
            return addr,m,K
        plan={}
        for g in rank.graphs:
            if not g.name.startswith("speculative1x") or 'p' not in g.name.split('x')[-1]:continue
            ns,es=unpack(g)
            hits={i:matched(n) for i,n in enumerate(ns) if matched(n)}
            if len(hits)<75:continue
            plan[g.name]=(ns,es,hits)
        assert plan
        addrs=sorted(set.intersection(*[{v[0] for v in hits.values()} for _,_,hits in plan.values()]))
        assert len(addrs)>=75
        offsets=[];tiles=[];indexes=[];total=0
        for i,a in enumerate(addrs):
            v=vs[a]
            assert a+v.nbytes<=allo.address+allo.nbytes and (not i or offsets[-1]+tiles[-1]*8192<=v.offset)
            offsets.append(v.offset);tiles.append(v.nbytes//8192);indexes.append(total)
            total+=v.nbytes//512
        byaddr=dict(zip(addrs,indexes))
        tasks=set()
        import bisect
        for name,(ns,es,hits) in plan.items():
            for i,n in enumerate(ns):
                if not n.HasField("kernel"):continue
                for j,arg in enumerate(n.kernel.arguments):
                    for off in range(0,len(arg.data)-7,4):
                        p=int.from_bytes(arg.data[off:off+8],"little")
                        ix=bisect.bisect_right(addrs,p)-1
                        if ix>=0 and p<addrs[ix]+vs[addrs[ix]].nbytes:
                            assert i in hits and p==hits[i][0] and j==1 and off==0,(name,i,j,off,vs[addrs[ix]].name)
                            tasks.add(hits[i][1:])
        # Only graph readers of the exact same 86 attention matrices are admitted.
        assert len(addrs)==87
        att=set(a for a in addrs if '.attention[' in vs[a].name)
        assert len(att)==86
        widths={a:K for _,_,hits in plan.values() for a,m,K in hits.values() if a in att}
        assert set(widths)==att and all(k in (2560,3072) for k in widths.values())
        tcplans={}
        for g in rank.graphs:
            if not (g.name.startswith(('speculative4x3p','speculative6x3p','speculative8x3p')) and 9<=int(g.name.split('p')[-1])<=16):continue
            ns,es=unpack(g)
            th={}
            for i,n in enumerate(ns):
                if not n.HasField('kernel'):continue
                k=n.kernel;f=rank.functions[k.function]
                for j,arg in enumerate(k.arguments):
                    for off in range(0,len(arg.data)-7,4):
                        p=int.from_bytes(arg.data[off:off+8],"little")
                        ix=bisect.bisect_right(addrs,p)-1
                        if ix<0 or addrs[ix] not in att or p>=addrs[ix]+vs[addrs[ix]].nbytes:continue
                        assert p==addrs[ix] and j==1 and off==0 and i not in th
                        assert 'TensorCoreGemvKernel' in f.symbol and len(k.arguments)==11
                        assert list(f.parameter_sizes)==[16,16,16,16,8,8,4,8,8,8,4]
                        live,K,ws,N,alpha=[int.from_bytes(z.data,'little') for z in k.arguments[6:]]
                        assert K==widths[p] and ws==K and N*K*2==vs[p].nbytes and live==int(g.name.split('p')[-1])
                        assert alpha==1065353216 and list(k.grid)==[N//16,1,1] and list(k.block)==[256,1,1]
                        assert N%16==0 and k.shared==8208
                        th[i]=(p,live,K)
            assert {p for p,_,_ in th.values()}==att,(g.name,len(th))
            tcplans[g.name]=(ns,es,th)
        assert len(tcplans)==14
        names={g.name for g in rank.graphs}
        assert 'speculative8x3p24' in names and 'resume8' in names,sorted(names)
        print("catalog",len(names),sorted(n for n in names if n.startswith("speculative8")))
        print('pack',sr.rank,len(addrs),'tc',[(name,len(t[2])) for name,t in tcplans.items()],'single',list(plan))
        src=f"#define MARKS {total}\n#define NMAT {len(tiles)}\n"
        for name,vals in [('offsets',offsets),('tiles',tiles),('indexes',indexes),('widths',[widths.get(a,0) for a in addrs])]:
            src+='__constant__ unsigned long long '+name+'[NMAT]={'+','.join(map(str,vals))+'};\n'
        src+=(Path(__file__).resolve().parents[1]/'kernels/dual.cuh').read_text()
        prefix=f'tune/{sys.argv[2]}r{sr.rank}'
        Path(prefix+'.cu').write_text(src)
        subprocess.run(['nvcc','-arch=sm_89','-cubin','-O3',prefix+'.cu','-o',prefix+'.cubin'],check=True)
        rid=len(rank.resources);r=rank.resources.add();r.CopyFrom(rank.resources[0])
        r.resource_id=30000+sr.rank*1000+rid
        assert len({x.resource_id for x in rank.resources})==len(rank.resources)
        rank.modules.add(name='venusb16',cubin=rid)
        changes[rid]=Path(prefix+'.cubin').read_bytes()
        xf=len(rank.functions)
        rank.functions.add(module='venusb16',symbol='transform',parameter_sizes=[8,4])
        fids={}
        for M,K in sorted(tasks):
            fids[M,K]=len(rank.functions)
            rank.functions.add(module='venusb16',symbol=f'bf{M}_{K}',parameter_sizes=[8,8,8,4])
        tcf={}
        for K in (2560,3072):
            tcf[K]=len(rank.functions)
            rank.functions.add(module='venusb16',symbol=f'tc{K}',parameter_sizes=[8,8,8,4,4])
        gate_rid=len(rank.resources)
        res=rank.resources.add();res.CopyFrom(rank.resources[0]);res.resource_id=31000+sr.rank*1000+gate_rid
        assert len({x.resource_id for x in rank.resources})==len(rank.resources)
        rank.modules.add(name='venusgate',cubin=gate_rid)
        changes[gate_rid]=Path('tune/gate16w2.cubin').read_bytes()
        gate_id=len(rank.functions)
        rank.functions.add(module='venusgate',symbol='projection_gate',parameter_sizes=[8,8,8,8,4,8,8])
        wide_rid=len(rank.resources)
        res=rank.resources.add();res.CopyFrom(rank.resources[0]);res.resource_id=34000+sr.rank*1000+wide_rid
        assert len({x.resource_id for x in rank.resources})==len(rank.resources)
        rank.modules.add(name='venuswidegate',cubin=wide_rid)
        changes[wide_rid]=Path('tune/gate16w4m24.cubin').read_bytes()
        wide_id=len(rank.functions)
        rank.functions.add(module='venuswidegate',symbol='projection_gate',parameter_sizes=[8,8,8,8,4,8,8])
        gates=0
        for g in rank.graphs:
            if "prefill" not in g.name and not g.name.startswith(("speculative","decode","mixed","resume")):
                # Guard every non-inference graph as well. Unpack before any
                # foreign consumer of a packed weight, including new graph kinds.
                uses=False
                for n in unpack(g)[0]:
                    if not n.HasField("kernel"):continue
                    for arg in n.kernel.arguments:
                        for off in range(0,len(arg.data)-7,4):
                            p=int.from_bytes(arg.data[off:off+8],"little")
                            ix=bisect.bisect_right(addrs,p)-1
                            if ix>=0 and p<addrs[ix]+vs[addrs[ix]].nbytes:uses=True
                if not uses:continue
                print("restore before",g.name)
            if g.name in plan:
                ns,es,hits=plan[g.name]
                for i,(a,M,K) in hits.items():
                    if a not in byaddr:continue
                    k=ns[i].kernel
                    vals=[k.arguments[j].data[:8] for j in (0,1,3)]+[struct.pack("<I",byaddr[a])]
                    k.function=fids[M,K];k.shared=0
                    del k.arguments[:]
                    for val in vals:k.arguments.add(data=val)
                    if k.function not in g.functions:g.functions.append(k.function)
            elif g.name in tcplans:
                ns,es,hits=tcplans[g.name]
                for i,(a,M,K) in hits.items():
                    k=ns[i].kernel
                    vals=[k.arguments[j].data[:8] for j in (0,1,3)]+[struct.pack('<I',M),struct.pack('<I',byaddr[a])]
                    k.function=tcf[K];k.shared=0
                    del k.arguments[:]
                    for val in vals:k.arguments.add(data=val)
                    if k.function not in g.functions:g.functions.append(k.function)
            else:ns,es=unpack(g)
            mode=1 if g.name in plan else (2 if g.name in tcplans else 0)
            # Keep the BM16 gate for small graphs. Only packed 6/8 use BM32.
            if g.name.startswith(('speculative1x','speculative2x','speculative4x')):
                for n in ns:
                    if not n.HasField('kernel'):continue
                    k=n.kernel;f=rank.functions[k.function]
                    if f.symbol!='projection_gate':continue
                    assert list(f.parameter_sizes)==[8,8,8,8,4,8,8] and k.shared==40960
                    assert list(k.grid)==[1,80,1] and list(k.block)==[128,1,1]
                    assert 1<=int.from_bytes(k.arguments[4].data,'little')<=12
                    k.function=gate_id;k.grid[1]=160;k.block[0]=64;k.shared=20480
                    if gate_id not in g.functions:g.functions.append(gate_id)
                    gates+=1
            if g.name.startswith(('speculative6x3p','speculative8x3p')):
                for n in ns:
                    if not n.HasField('kernel'):continue
                    k=n.kernel;f=rank.functions[k.function]
                    if f.symbol!='projection_gate':continue
                    assert list(f.parameter_sizes)==[8,8,8,8,4,8,8] and k.shared==40960
                    assert list(k.grid)==[1,80,1] and list(k.block)==[128,1,1]
                    assert 1<=int.from_bytes(k.arguments[4].data,'little')<=24
                    k.function=wide_id;k.grid[1]=160;k.block[0]=128;k.shared=24576
                    if wide_id not in g.functions:g.functions.append(wide_id)
                    gates+=1
            roots=set(range(len(ns)))-{e.destination for e in es}
            assert roots
            front=[]
            # A graph barrier separates the old layout's restoration and the new packing.
            for value in ([mode|4,mode] if mode else [4]):
                nd=rt.Node();k=nd.kernel;k.function=xf;k.grid.extend([512,1,1]);k.block.extend([256,1,1])
                k.arguments.add(data=struct.pack('<Q',allo.address))
                k.arguments.add(data=struct.pack('<I',value))
                front.append(nd)
            g.functions.append(xf)
            shift=len(front)
            for e in es:e.source+=shift;e.destination+=shift
            es=[rt.Edge(source=shift-1,destination=i+shift,data=bytes(8)) for i in sorted(roots)]+es
            if shift==2:es.insert(0,rt.Edge(source=0,destination=1,data=bytes(8)))
            ns=front+ns;g.node_count=len(ns);g.edge_count=len(es)
            changes[g.resource]=b''.join(encoded(n) for n in ns+es)
        print("gate nodes",gates);assert gates>100
        for old_pid in sorted({rank.resources[j].stored.payload_id for j in changes}):
            loca = loc_map[old_pid]
            orig_blob = orig_dir / loca.file
            dest_blob = dest_dir / loca.file
            if dest_blob.exists():
                dest_blob.unlink()
            with orig_blob.open("rb") as fp:
                bhlen = int.from_bytes(fp.read(8), "little")
                bhead = json.loads(fp.read(bhlen))
                bindex = fp.tell()
                bpayload = fp.read()
            assert digest(bpayload) == old_pid
            new_buf = bytearray()
            for idx_r, x in enumerate(rank.resources):
                if x.stored.payload_id != old_pid:
                    continue
                a = x.stored.offset
                blk = bpayload[a : a + x.stored.nbytes]
                assert len(x.chunk_sha256) == 1 and digest(blk) == x.chunk_sha256[0]
                if idx_r in changes:
                    blk = compress_zstd(changes[idx_r])
                    x.decoded_nbytes = len(changes[idx_r])
                    x.chunk_sha256[0] = digest(blk)
                x.stored.offset = len(new_buf)
                x.stored.nbytes = len(blk)
                new_buf.extend(blk)
            new_hsh = digest(bytes(new_buf))
            for x in rank.resources:
                if x.stored.payload_id == old_pid:
                    x.stored.payload_id = new_hsh
            pd = next(p for p in rank.payloads if p.id == old_pid)
            pd.id = new_hsh
            pd.nbytes = len(new_buf)
            loca.payload_id = new_hsh
            bhead[loca.tensor].update(shape=[len(new_buf)], data_offsets=[0, len(new_buf)])
            write_st(dest_blob, bhead, bindex, bytes(new_buf))

        sr.body = rank.SerializeToString()
        dep.ranks[sr.rank].body_digest = digest(sr.body)

    deploy.body = dep.SerializeToString()
    core.deployments[0].body_digest = digest(deploy.body)
    m.core_id = digest(m.core_id + deploy.body + b"venus-tc68-v1")
    core.core_id = m.core_id
    m.core_body = core.SerializeToString()
    for sr in m.ranks:
        sr.signature = key.sign(sig_msg(m, 3, sr.rank, sr.body))
    deploy.signature = key.sign(sig_msg(m, 2, 0, deploy.body))
    m.core_signature = key.sign(sig_msg(m, 1, 0, m.core_body))

    manifest_bytes = m.SerializeToString()
    ls_bytes = locations.SerializeToString()
    assert len(ls_bytes) == len(get_key("flare.locations"))
    body = bytearray(full_tail)
    pad = h["align.000000"]["data_offsets"][1] - len(manifest_bytes)
    if pad < 0:
        extra = ((-pad + 4095)//4096)*4096
        old_end = h["align.000000"]["data_offsets"][1]
        body[old_end:old_end] = bytes(extra)
        for k,v in h.items():
            if "data_offsets" in v and v["data_offsets"][0] >= old_end:
                v["data_offsets"] = [i + extra for i in v["data_offsets"]]
        pad += extra
    body[: len(manifest_bytes) + pad] = manifest_bytes + bytes(pad)
    h["align.000000"].update(shape=[pad], data_offsets=[len(manifest_bytes), len(manifest_bytes) + pad])
    h["flare.manifest"].update(shape=[len(manifest_bytes)], data_offsets=[0, len(manifest_bytes)])
    a, b = h["flare.locations"]["data_offsets"]
    body[a:b] = ls_bytes
    out_st = dest_dir / "model.safetensors"
    write_st(out_st, h, pos, bytes(body))
    print(f"SUCCESS! Built signed optimized core: {out_st}")
    print(f"SHA256: {digest(out_st.read_bytes()).hex()}")
    return out_st
tag=sys.argv[2]
assert tag.isalnum()
out=optimize(orig_dir,orig_dir.parent/('venus-'+tag))
Path('tune/'+tag+'.path').write_text(str(out)+'\n')
