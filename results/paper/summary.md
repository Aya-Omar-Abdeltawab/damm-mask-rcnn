# Results

### Pretraining set

| Split | Box AP75 | Mask AP75 | Mask AP |
|---|---|---|---|
| val | 85.5 | 89.6 | 77.8 |
| test | 85.1 | 87.5 | 76.5 |

### Lab setups (Detect-LES) - our Mask R-CNN, mask AP75

| Setup | 0-shot | 20-shot | 50-shot |
|---|---|---|---|
| perfect_setup | 98.0 | 100.0 | 100.0 |
| black_multi_mice | 68.2 | 85.4 | 82.0 |
| colorful_multi_mice | 65.0 | 74.3 | 76.8 |
| playground | 38.2 | 58.2 | 57.9 |
| light_dark_nest | 94.8 | 93.3 | 94.5 |
| **Mean** | **72.9** | **82.2** | **82.2** |

### Public setups (Detect-PAES) - our Mask R-CNN, mask AP75

| Setup | 0-shot | 20-shot | 50-shot |
|---|---|---|---|
| golden_open_feild | 100.0 | 100.0 | 100.0 |
| golden_home_cage_greyscale | 97.9 | 100.0 | 100.0 |
| golden_home_cage_color | 92.1 | 98.9 | 98.8 |
| mars_multi | 77.0 | 95.5 | 94.9 |
| trimice_dlc | 92.7 | 100.0 | 100.0 |
| pennington_maze | 0.7 | 18.4 | 19.3 |
| mcdannald_rat_operant_chamber | 25.8 | 83.3 | 92.7 |
| **Mean** | **69.4** | **85.2** | **86.5** |

### Challenge setups - our Mask R-CNN, mask AP75

| Setup | 0-shot | 5-shot | 10-shot | 20-shot |
|---|---|---|---|---|
| top_white_DSLR | 80.6 | 97.9 | 98.0 | 98.0 |
| top_white_actioncam | 82.1 | 95.0 | 97.8 | 97.8 |
| top_black_DSLR | 92.0 | 93.2 | 95.5 | 96.6 |
| top_black_actioncam | 98.6 | 97.8 | 100.0 | 100.0 |
| top_brown_DSLR | 95.0 | 95.8 | 95.8 | 98.0 |
| top_brown_actioncam | 88.6 | 94.9 | 93.9 | 95.9 |
| ratcage_white_DSLR | 84.9 | 88.4 | 88.5 | 89.5 |
| ratcage_white_actioncam | 67.8 | 79.3 | 78.5 | 80.6 |
| ratcage_black_DSLR | 51.3 | 76.6 | 79.5 | 84.7 |
| ratcage_black_actioncam | 32.2 | 67.4 | 75.2 | 73.9 |
| ratcage_brown_DSLR | 34.7 | 73.0 | 78.1 | 81.3 |
| ratcage_brown_actioncam | 11.1 | 50.1 | 51.8 | 62.1 |
| grate_white_DSLR | 86.2 | 94.3 | 94.2 | 94.4 |
| grate_white_actioncam | 85.2 | 92.8 | 96.9 | 95.8 |
| grate_black_DSLR | 64.0 | 88.6 | 89.7 | 91.6 |
| **Mean** | **70.3** | **85.7** | **87.6** | **89.3** |

### Zero-shot tracking with SORT - our Mask R-CNN

| Video | Animals | Frames | Metric | Score | ID switches |
|---|---|---|---|---|---|
| epm_1 | 1 | 2407 | TA50 | 97.8 | - |
| golden_mouse_open_field_social_familiarity_cd1_absent_01 | 1 | 1386 | TA50 | 100.0 | - |
| mcdannald_rat_operant_chamber_conditioning_02 | 1 | 828 | TA50 | 50.9 | - |
| oft_12 | 1 | 1083 | TA50 | 96.4 | - |
| pennington_mouse_operant_chamber_exploration_02 | 1 | 1509 | TA50 | 91.9 | - |
| single_spinach | 1 | 1521 | TA50 | 80.4 | - |
| smear_mouse_operant_chamber_olfactory_search_raw_01 | 1 | 145 | TA50 | 97.2 | - |
| golden_mouse_home_cage_social_72 | 2 | 1460 | MOTA | 87.5 | 5 |
| golden_mouse_operant_chamber_social_self_admin_09 | 2 | 430 | MOTA | 98.7 | 0 |
| mouse024_task1_annotator1 | 2 | 1952 | MOTA | 89.8 | 0 |
| multi_ir_lighting | 2 | 365 | MOTA | 23.6 | 5 |
| top_white_iphone_3 | 3 | 174 | MOTA | 91.4 | 0 |
