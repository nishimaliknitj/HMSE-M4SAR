# M4-SAR

M4-SAR (Wang et al., arXiv:2505.10931) has 112,174 paired optical and SAR chips of 512 x 512 pixels with oriented boxes in six categories: bridge, harbor, oil tank, playground, airport and wind turbine. The first 56,087 files are 10 m optical with VH SAR, the rest are 60 m optical with VV SAR.

The split used here is 56,116 train, 22,112 validation and 33,946 test chips (the YOLO validator evaluates 22,104 validation and 33,938 test chips).

Class ids in the label files follow the order of the categories above (0 bridge, 1 harbor, 2 oil tank, 3 playground, 4 airport, 5 wind turbine); this order matches the category order given by the dataset authors and was checked on sample chips.

Expected layout (Kaggle: mrearthworm/m4-sar):

```
M4-SAR/
  optical/images/{train,val,test}/*.jpg   optical/labels/{train,val,test}/*.txt
  sar/images/{train,val,test}/*.jpg
```

Labels are YOLO-OBB lines: `class x1 y1 x2 y2 x3 y3 x4 y4`, normalised.
