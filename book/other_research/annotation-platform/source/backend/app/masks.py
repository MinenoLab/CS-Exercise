"""セマンティッククラスと編集対象所属の不変ペア．標準ライブラリのみ．"""
from dataclasses import dataclass
import struct
import zlib

BACKGROUND, UNDECIDED, IGNORE = 0, 65534, 65535
MAX_PIXELS = 32_000_000
HEADER = struct.Struct('<4sBII')

@dataclass(frozen=True)
class SemanticMask:
    width: int
    height: int
    classes: tuple[int, ...]
    owners: tuple[int, ...]

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int or min(self.width,self.height)<=0 or self.width*self.height>MAX_PIXELS:
            raise ValueError('画像寸法が不正または上限を超えています．')
        object.__setattr__(self,'classes',tuple(self.classes))
        object.__setattr__(self,'owners',tuple(self.owners))
        if len(self.classes)!=self.width*self.height or len(self.owners)!=len(self.classes):
            raise ValueError('クラスマップと所属マップの寸法が一致しません．')
        if any(type(v) is not int or not 0<=v<=65535 for v in self.classes):
            raise ValueError('クラス値が不正です．')
        if any(type(v) is not int or not 0<=v<=4294967295 for v in self.owners):
            raise ValueError('所属IDが不正です．')
        if any(c in (BACKGROUND,UNDECIDED,IGNORE) and o for c,o in zip(self.classes,self.owners)):
            raise ValueError('背景・未判定・無視領域には所属を設定できません．')

    def validate_catalog(self, classes, objects):
        if any(c not in (BACKGROUND,UNDECIDED,IGNORE) and c not in classes for c in self.classes):
            raise ValueError('定義されていないクラスです．')
        if any(o and (o not in objects or objects[o]!=c) for c,o in zip(self.classes,self.owners)):
            raise ValueError('所属IDとクラスが一致しません．')

    def encode(self):
        raw=struct.pack('<'+'H'*len(self.classes),*self.classes)+struct.pack('<'+'I'*len(self.owners),*self.owners)
        return HEADER.pack(b'APSM',1,self.width,self.height)+zlib.compress(raw)

    @classmethod
    def decode(cls,payload):
        if len(payload)<HEADER.size: raise ValueError('マスクが途中で切れています．')
        magic,version,w,h=HEADER.unpack_from(payload)
        if magic!=b'APSM' or version!=1 or not w or not h or w*h>MAX_PIXELS:
            raise ValueError('未対応または不正なマスク形式です．')
        size=w*h*6
        decompressor=zlib.decompressobj()
        try: raw=decompressor.decompress(payload[HEADER.size:],size+1)
        except zlib.error as exc: raise ValueError('圧縮データが不正です．') from exc
        if len(raw)!=size or not decompressor.eof or decompressor.unused_data:
            raise ValueError('マスクの長さが不正です．')
        return cls(w,h,struct.unpack_from('<'+'H'*(w*h),raw),struct.unpack_from('<'+'I'*(w*h),raw,w*h*2))
