"""Check unchanged small-buffer PTX and correct packing beyond a 32-bit offset."""

import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def normalized_ptx(text):
    # Compare generated instructions, excluding source paths and DWARF tables.
    text=re.split(r"\n\s*\.section\s+\.debug_",text,maxsplit=1)[0]
    return "\n".join(line.strip() for line in text.splitlines()
                     if line.strip() and not re.match(r"\s*(//|\.file\b|\.loc\b)",line))


def compile_checks(old,new):
    assert not torch.cuda.is_initialized()
    pointers={name:"*bf16" for name in ("PK","PV","GK","GV","K","V","OUT")}
    pointers["AGES"]="*i64"
    constants=dict(P=800,G=256,L=1056,H=8,REPEAT=4,D=64,out_side=2*8*2162688,
                   out_row=2162688,k0=512,k1=64,k3=1,v0=512,v1=64,v3=1,KEEP=True,BLOCK=256)
    def compile_one(fn,args):
        signature=dict(pointers,**{k:"constexpr" for k in args})
        return triton.compile(ASTSource(fn,signature,constexprs=args),
                              target=GPUTarget("cuda",120,32),options={"num_warps":4}).asm["ptx"]
    results=[]
    for keep in (False,True):
        for side in (2*8*2162688,2*413*2162688):
            c=dict(constants,KEEP=keep,out_side=side)
            a,b=normalized_ptx(compile_one(old,c)),normalized_ptx(compile_one(new,c))
            assert a==b,(keep,side,"\n".join(list(difflib.unified_diff(a.splitlines(),b.splitlines()))[:50]))
            results.append(dict(keep=keep,out_side=side,identical_ptx=True,
                                ptx_sha256=hashlib.sha256(a.encode()).hexdigest()))
    large=dict(constants,out_side=2231894016)
    failed=False
    try:
        compile_one(old,large)
    except triton.compiler.errors.CompilationError as error:
        assert "out of range for type int32" in str(error)
        failed=True
    assert failed,"Original failure was not reproduced"
    fixed=compile_one(new,large)
    assert not torch.cuda.is_initialized(),"Offline verification created a GPU context"
    return dict(small_specializations=results,original_large_compile_failed=True,
                corrected_large_compile_passed=True,corrected_ptx_sha256=hashlib.sha256(fixed.encode()).hexdigest())


def gpu_checks(kernel):
    # Only touch small logical rows, separated by a real allocation > 4 GiB.
    # The expected output checks prompt alignment, generated history, repeated
    # heads, current tokens, both K/V banks and the KEEP publication side effect.
    b,h,p,g,d,repeat,length=2,2,3,4,8,2,8
    def data(shape,shift):
        return (torch.arange(torch.tensor(shape).prod().item(),device="cuda")
                .reshape(shape)%113+shift).to(torch.bfloat16)
    pk,pv=data((b,h,p,d),1),data((b,h,p,d),151)
    original_gk,original_gv=data((b,h,g,d),301),data((b,h,g,d),451)
    k,v=data((b,h,1,d),601),data((b,h,1,d),751)
    ages=torch.tensor([1,3],device="cuda",dtype=torch.int64)
    out_row=h*repeat*length*d
    side=2**31+1024
    results=[]
    for keep in (False,True):
        gk,gv=original_gk.clone(),original_gv.clone()
        allocation=torch.empty(side+b*out_row,device="cuda",dtype=torch.bfloat16)
        out=torch.as_strided(allocation,(2,b,h*repeat,length,d),
                             (side,out_row,length*d,d,1))
        kernel[(triton.cdiv(out_row,256),b,2)](
            pk,pv,gk,gv,k,v,out,ages,p,g,length,h,repeat,d,side,out_row,
            k.stride(0),k.stride(1),k.stride(3),v.stride(0),v.stride(1),v.stride(3),keep,256)
        actual=out.cpu()
        expected=torch.zeros_like(actual)
        for bank,(prefix,generated,current) in enumerate(((pk,original_gk,k),(pv,original_gv,v))):
            for row,age in enumerate((1,3)):
                text=torch.cat((prefix[row],generated[row,:,:age],current[row]),dim=1).cpu()
                expected[bank,row,:,-text.size(1):]=text.repeat_interleave(repeat,dim=0)
        assert torch.equal(actual,expected),(keep,"packed rows differ")
        for actual_bank,original,current in ((gk,original_gk,k),(gv,original_gv,v)):
            expected_bank=original.clone()
            if keep:
                for row,age in enumerate((1,3)):
                    expected_bank[row,:,age]=current[row,:,0]
            assert torch.equal(actual_bank,expected_bank),(keep,"generated bank differs")
        results.append(dict(keep=keep,out_side=side,allocation_bytes=allocation.nbytes,correct=True))
        del allocation,out,actual
        torch.cuda.empty_cache()
    return dict(gpu=str(torch.cuda.get_device_properties(0).uuid),cases=results)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original",type=Path,required=True)
    ap.add_argument("--corrected",type=Path,required=True)
    ap.add_argument("--gpu",action="store_true")
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    old=module(a.original,"latency_pack_original")._pack_ink
    new=module(a.corrected,"latency_pack_corrected")._pack_ink
    result={"compile":compile_checks(old,new)}
    if a.gpu:
        from gpu_activity import GPUActivity, GPUInterferenceError
        torch.cuda.init()
        activity=GPUActivity(str(torch.cuda.get_device_properties(0).uuid))
        activity.wait_exclusive()
        started=time.time()
        result["gpu"]=gpu_checks(new)
        result["gpu_activity"]=activity.since(started)
        if result["gpu_activity"]["foreign_samples"]:
            raise GPUInterferenceError("GPU validation overlapped another process")
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    from gpu_activity import GPUInterferenceError
    try:
        main()
    except GPUInterferenceError as error:
        print(error)
        raise SystemExit(75)
