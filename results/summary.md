# Results

### Pretraining set

| Split | Box AP75 | Mask AP75 | Mask AP |
|---|---|---|---|
| val | 90.4 | 92.1 | 80.8 |
| test | 88.0 | 89.0 | 77.8 |

### Lab setups (Detect-LES) - our Mask R-CNN, mask AP75

| Setup | 0-shot | 20-shot | 50-shot |
|---|---|---|---|
| perfect_setup | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| black_multi_mice | 85.7 ± 3.0 | 88.0 ± 2.6 | 89.0 ± 2.5 |
| colorful_multi_mice | 61.5 ± 4.6 | 65.8 ± 2.6 | 67.8 ± 2.5 |
| playground | 43.2 ± 7.5 | 46.4 ± 7.7 | 45.4 ± 9.4 |
| light_dark_nest | 98.3 ± 1.3 | 97.1 ± 2.7 | 97.6 ± 1.7 |
| **Mean** | **77.7** | **79.4** | **80.0** |

### Lab setups (Detect-LES) - released DAMM weights, box AP75

| Setup | 0-shot |
|---|---|
| perfect_setup | 100.0 ± 0.0 |
| black_multi_mice | 80.1 ± 4.2 |
| colorful_multi_mice | 63.3 ± 3.5 |
| playground | 43.7 ± 3.2 |
| light_dark_nest | 98.3 ± 1.2 |
| **Mean** | **77.1** |

### Public setups (Detect-PAES) - our Mask R-CNN, mask AP75

| Setup | 0-shot | 20-shot | 50-shot |
|---|---|---|---|
| golden_open_feild | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| golden_home_cage_greyscale | 95.6 ± 0.3 | 99.2 ± 0.7 | 99.2 ± 0.6 |
| golden_home_cage_color | 94.1 ± 1.8 | 98.6 ± 0.5 | 99.3 ± 0.5 |
| mars_multi | 79.9 ± 4.0 | 96.9 ± 1.3 | 95.7 ± 0.4 |
| trimice_dlc | 96.5 ± 1.3 | 99.7 ± 0.2 | 98.0 ± 1.6 |
| pennington_maze | 0.2 ± 0.2 | 12.8 ± 4.7 | 5.3 ± 1.5 |
| mcdannald_rat_operant_chamber | 20.6 ± 2.2 | 73.8 ± 1.7 | 82.1 ± 2.9 |
| **Mean** | **69.5** | **83.0** | **82.8** |

### Public setups (Detect-PAES) - released DAMM weights, box AP75

| Setup | 0-shot |
|---|---|
| golden_open_feild | 98.5 ± 1.1 |
| golden_home_cage_greyscale | 98.5 ± 0.6 |
| golden_home_cage_color | 89.3 ± 4.0 |
| mars_multi | 83.5 ± 2.5 |
| trimice_dlc | 97.6 ± 1.0 |
| pennington_maze | 20.6 ± 1.6 |
| mcdannald_rat_operant_chamber | 31.4 ± 1.8 |
| **Mean** | **74.2** |

### Challenge setups - our Mask R-CNN, mask AP75

| Setup | 0-shot | 20-shot |
|---|---|---|
| top_white_DSLR | 76.4 | 98.0 |
| top_white_actioncam | 72.5 | 97.4 |
| top_black_DSLR | 87.8 | 97.6 |
| top_black_actioncam | 98.2 | 100.0 |
| top_brown_DSLR | 90.4 | 99.0 |
| top_brown_actioncam | 86.7 | 99.0 |
| ratcage_white_DSLR | 75.4 | 91.5 |
| ratcage_white_actioncam | 45.7 | 83.3 |
| ratcage_black_DSLR | 57.5 | 77.6 |
| ratcage_black_actioncam | 31.8 | 80.7 |
| ratcage_brown_DSLR | 27.2 | 84.3 |
| ratcage_brown_actioncam | 12.0 | 56.2 |
| grate_white_DSLR | 81.8 | 96.5 |
| grate_white_actioncam | 80.3 | 92.5 |
| grate_black_DSLR | 59.9 | 89.3 |
| grate_black_actioncam | 70.3 | 86.4 |
| grate_brown_DSLR | 24.4 | 84.1 |
| grate_brown_actioncam | 42.0 | 71.8 |
| **Mean** | **62.2** | **88.1** |

### Challenge setups - released DAMM weights, box AP75

| Setup | 0-shot |
|---|---|
| top_white_DSLR | 84.3 |
| top_white_actioncam | 69.4 |
| top_black_DSLR | 91.5 |
| top_black_actioncam | 93.9 |
| top_brown_DSLR | 86.6 |
| top_brown_actioncam | 69.8 |
| ratcage_white_DSLR | 83.1 |
| ratcage_white_actioncam | 64.0 |
| ratcage_black_DSLR | 46.0 |
| ratcage_black_actioncam | 28.3 |
| ratcage_brown_DSLR | 21.4 |
| ratcage_brown_actioncam | 13.3 |
| grate_white_DSLR | 86.5 |
| grate_white_actioncam | 78.2 |
| grate_black_DSLR | 59.4 |
| grate_black_actioncam | 72.2 |
| grate_brown_DSLR | 33.0 |
| grate_brown_actioncam | 37.1 |
| **Mean** | **62.1** |

### Zero-shot tracking with SORT - our Mask R-CNN

| Video | Animals | Frames | Metric | Score | ID switches |
|---|---|---|---|---|---|
| epm_1 | 1 | 2407 | TA50 | 100.0 | - |
| golden_mouse_open_field_social_familiarity_cd1_absent_01 | 1 | 1386 | TA50 | 99.8 | - |
| mcdannald_rat_operant_chamber_conditioning_02 | 1 | 828 | TA50 | 54.1 | - |
| oft_12 | 1 | 1083 | TA50 | 88.5 | - |
| pennington_mouse_operant_chamber_exploration_02 | 1 | 1509 | TA50 | 90.1 | - |
| single_spinach | 1 | 1521 | TA50 | 93.2 | - |
| smear_mouse_operant_chamber_olfactory_search_raw_01 | 1 | 145 | TA50 | 98.6 | - |
| golden_mouse_home_cage_social_72 | 2 | 1460 | MOTA | 79.1 | 3 |
| golden_mouse_operant_chamber_social_self_admin_09 | 2 | 430 | MOTA | 96.2 | 0 |
| mouse024_task1_annotator1 | 2 | 1952 | MOTA | 90.6 | 0 |
| multi_ir_lighting | 2 | 365 | MOTA | 37.7 | 3 |
| top_white_iphone_3 | 3 | 174 | MOTA | 89.2 | 0 |

### Zero-shot tracking with SORT - released DAMM weights

| Video | Animals | Frames | Metric | Score | ID switches |
|---|---|---|---|---|---|
| epm_1 | 1 | 2407 | TA50 | 98.6 | - |
| golden_mouse_open_field_social_familiarity_cd1_absent_01 | 1 | 1386 | TA50 | 100.0 | - |
| mcdannald_rat_operant_chamber_conditioning_02 | 1 | 828 | TA50 | 68.4 | - |
| oft_12 | 1 | 1083 | TA50 | 99.1 | - |
| pennington_mouse_operant_chamber_exploration_02 | 1 | 1509 | TA50 | 91.2 | - |
| single_spinach | 1 | 1521 | TA50 | 76.1 | - |
| smear_mouse_operant_chamber_olfactory_search_raw_01 | 1 | 145 | TA50 | 92.4 | - |
| golden_mouse_home_cage_social_72 | 2 | 1460 | MOTA | 77.9 | 5 |
| golden_mouse_operant_chamber_social_self_admin_09 | 2 | 430 | MOTA | 98.0 | 0 |
| mouse024_task1_annotator1 | 2 | 1952 | MOTA | 90.0 | 1 |
| multi_ir_lighting | 2 | 365 | MOTA | 47.1 | 7 |
| top_white_iphone_3 | 3 | 174 | MOTA | 95.8 | 0 |
