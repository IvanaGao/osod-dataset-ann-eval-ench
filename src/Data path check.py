data = {
    "train": [
        {
            "root": "/your_path/datasets/grounding_pretrain/objects365_v1/Objects365_v1/train/",
            "anno": "/your_path/datasets/grounding_pretrain/objects365_v1/Objects365_v1/annotations/objects365_train.json",
            "data_name": "o365v1",
            "data_type": "det",
            "anno_protocol": "coco"
        },
        {
            "root": "/your_path/datasets/grounding_pretrain/flickr30k/flickr30k_images/train/",
            "anno": "/your_path/datasets/grounding_pretrain/flickr30k/flickr30k_images/annotations/instances_train_coco_rec.json",
            "data_name": "flickr30k_train",
            "data_type": "rec",
            "anno_protocol": "coco"
        },
        {
            "root": "/your_path/datasets/grounding_pretrain/gqa/images/",
            "anno": "/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json",
            "data_name": "gqa_train",
            "data_type": "rec",
            "anno_protocol": "coco"
        },
        {
            "root": "/your_path/datasets/grounding_pretrain/vg/images/",
            "anno": "/your_path/datasets/grounding_pretrain/vg/annotations/instances_train_coco_rec_nms0.7_object.json",
            "data_name": "vg_train",
            "data_type": "rec",
            "anno_protocol": "coco"
        },
        {
            "root": "/your_path/datasets/grounding_pretrain/vg/images/",
            "anno": "/your_path/datasets/grounding_pretrain/vg/annotations/instances_train_coco_rec_nms0.7_region.json",
            "data_name": "vg_train",
            "data_type": "rec",
            "anno_protocol": "coco"
        },
        {
            "root": "/your_path/datasets/grounding_pretrain/v3det/",
            "anno": "/your_path/datasets/grounding_pretrain/v3det/annotations/v3det_2023_v1_train_allvalid.json",
            "data_name": "v3det",
            "data_type": "det",
            "anno_protocol": "coco"
        },
        {
            "root": "/your_path/datasets/grounding_pretrain/real_grit/",
            "anno": "/your_path/datasets/grounding_pretrain/real_grit/annotations/instances_train_nc_1m_coco_rec.json",
            "data_name": "grit",
            "data_type": "rec",
            "anno_protocol": "coco"
        }
    ],
    "val": [
        {
            "root": "/your_path/datasets/grounding_pretrain/coco/val2017/",
            "anno": "/your_path/datasets/grounding_pretrain/coco/annotations/instances_val2017.json",
            "data_name": "coco_val2017",
            "data_type": "det",
            "anno_protocol": "coco"
        }
    ]
}
