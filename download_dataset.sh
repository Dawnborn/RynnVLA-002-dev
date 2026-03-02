#!/bin/bash
set -euo pipefail

# Define sync jobs: [gcs_source]=dest_root
# The folder name from source will be appended to dest_root
declare -A SYNC_JOBS=(
    # ["gs://dualarm-stations-training/dual_arm_return_handling"]="data"
    # ["gs://dualarm-stations-training/dual_arm_1item_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_1shot_pick_place"]="data"
    # ["gs://dualarm-stations-training/dual_arm_1shot_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_1shot_pickplace"]="data"
    # ["gs://dualarm-stations-training/dual_arm_bin_cable_twisting"]="data"
    # ["gs://dualarm-stations-training/dual_arm_bin_edge_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_corrner_placing"]="data"
    # ["gs://dualarm-stations-training/dual_arm_correct_placing"]="data"
    # ["gs://dualarm-stations-training/dual_arm_correctplacing"]="data"
    # ["gs://dualarm-stations-training/dual_arm_empty_bin"]="data"
    # ["gs://dualarm-stations-training/dual_arm_item_wrong_pick_trash_arm"]="data"
    # ["gs://dualarm-stations-training/dual_arm_label_obj_dropping"]="data"
    # ["gs://dualarm-stations-training/dual_arm_more_item_trash_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_novel_item"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_2"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_bin_edge_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_cablebending_bad_rotation_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_close_collission_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_corner_placing"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_more_item_trash_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_more_items_less_trash"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_one_arm_pick_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_pick_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_return_handling_pick_trash_inbetween"]="data"
    # ["gs://dualarm-stations-training/dual_arm_small_item_corner"]="data"
    # ["gs://dualarm-stations-training/dual_arm_small_trash_corner"]="data"
    # ["gs://dualarm-stations-training/dual_arm_standing_item"]="data"
    # ["gs://dualarm-stations-training/dual_arm_starting_item_corner"]="data"
    # ["gs://dualarm-stations-training/dual_arm_topdown_corner_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_transparent_label_obj"]="data"
    
    # ["gs://dualarm-stations-training-2/toolbox_opening"]="data"
    # # ["gs://dualarm-stations-training-2/toolbox_screw_sorting"]="data"
    # ["gs://dualarm-stations-training-2/toolbox_tool_sorting"]="data"
    # ["gs://dualarm-stations-training-2/toolbox_tray_insert_no mat"]="data"
    # ["gs://dualarm-stations-training-2/toolbox_tray_insert"]="data"

    # # ["gs://sereact_lerobot_data/merged_fisheye/merged_fisheye_dual_arm"]="data"

    # ["gs://dualarm-stations-training/dual_arm_new_open_toolbox_christ_way"]="data"
    # ["gs://dualarm-stations-training/dual_arm_tool_box_big_tool_placing"]="data"
    # ["gs://dualarm-stations-intermediate/dual_arm_tool_box_tray_placing"]="data"
    
    # ["gs://dualarm-stations-training/dual_arm_screw_sorting"]="data"
    # ["gs://dualarm-stations-training/dual_arm_vertical_screw_sorting"]="data"
    # ["gs://dualarm-stations-training/dual_arm_vertical_screw_sorting_place_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_vertical_screw_sorting_place_only"]="data"

    # ["gs://dualarm-stations-training/dual_arm_minimal_shelf"]="data"
    # ["gs://dualarm-stations-training/dual_arm_minimal_shelf_corrections"]="data"
    # ["gs://dualarm-stations-training/dual_arm_minimal_shelf_corrections_kaca"]="data"


    # ["gs://singlearm-stations-training/single_arm_sorting_boxes_bottles_REVERSE_CAM"]="data"
    # ["gs://singlearm-stations-training/single_arm_sorting_boxes_bottles_REVERSE_CAM_fast"]="data"
    # ["gs://singlearm-stations-training/single_arm_sorting_boxes_bottles_REVERSE_CAM_fast_bigdaddy"]="data"

    # ["gs://singlearm-stations-training/single_arm_sorting_boxes_bottles"]="data"
    
    # ["gs://singlearm_ur15_stations_training/BMW_avoid_collision"]="data"
    # ["gs://singlearm_ur15_stations_training/BMW_close_compartment"]="data"
    # ["gs://singlearm_ur15_stations_training/BMW_correct_placing"]="data"
    # ["gs://singlearm_ur15_stations_training/BMW_items_hover_change_compartment"]="data"
    # ["gs://singlearm_ur15_stations_training/BMW_items_reverse_cam_fast"]="data"
    # ["gs://singlearm_ur15_stations_training/BMW_items_reverse_cam_fast_2"]="data"
    ["gs://singlearm_ur15_stations_training/single_arm_sunvisors_Walid"]="data"

    # ["gs://singlearm_ur15_stations_training/ethernet_cable_connection"]="data"
    # ["gs://singlearm_ur15_stations_training/bmw_sunvisors"]="data"

    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_pickonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_placeonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_charger"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_shirt"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_2"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_pickonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_placeonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tshirt_pickonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tshirt_placeonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tshirt"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_homing_when_no_hand_detected"]="data"

    # ["gs://h1_box_flipping"]="data"

    # ["gs://dualarm-stations-training-2/returnh_general_pick_and_place"]="data"
    # ["gs://dualarm-stations-training-2/returnh_long_episodes"]="data"
    # ["gs://dualarm-stations-training-2/returnh_multipick_mixed"]="data"
    # ["gs://dualarm-stations-training-2/returnh_multipick_trash"]="data"
    # ["gs://dualarm-stations-training-2/returnh_objects"]="data"
    # ["gs://dualarm-stations-training-2/returnh_picking_only_items"]="data"
    # ["gs://dualarm-stations-training-2/returnh_picking_only_mixed"]="data"
    # ["gs://dualarm-stations-training-2/returnh_picking_only_trash"]="data"
    # ["gs://dualarm-stations-training-2/returnh_picking_only"]="data"
    # ["gs://dualarm-stations-training-2/returnh_placing_only_objects"]="data"
    # ["gs://dualarm-stations-training-2/returnh_trash"]="data"

    # ["gs://dualarm-stations-training/dual_arm_shoe_box"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_big_shoe"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_grab_sole_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_grip_sole_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_no_paper"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_paper_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_paper_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_place_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_recover_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_small_shoe"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_small_shoes_only"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_sole_box_grabbing"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_wird_arm_position_fix"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_wrong_hole_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoebox"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoe_box_recover_pick"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoebox_paper_recovery"]="data"
    # ["gs://dualarm-stations-training/dual_arm_shoebox_trash_only"]="data"
    
    # ["gs://dualarm-stations-training/dual_arm_sorting_g1"]="data"

    
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_pickonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_placeonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_charger"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_shirt"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_2"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_pickonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_placeonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tshirt_pickonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tshirt_placeonly"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tshirt"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_homing_when_no_hand_detected"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_newbin"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_newbin2"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_can_pickonly_newbin"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_newbin"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_newbin2"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_hand_out_a_tape_pickonly_newbin"]="data"
    # ["gs://humanoid_pick_and_place_training/humanoid_homing_when_no_hand_detected_newbin"]="data"

)

# Function to sync a single folder recursively
sync_folder() {
    local gcs_source="$1"
    local dest_root="$2"
    local folder_name="${gcs_source##*/}"
    
    echo "[START] Syncing ${gcs_source} -> ${dest_root}/${folder_name}..."
    
    DEST="${dest_root}/${folder_name}"
    mkdir -p "${DEST}"
    
    gsutil -m rsync -r "${gcs_source}/" "${DEST}/"
    
    echo "[DONE] ${folder_name}"
}

# Download all folders in parallel
echo "Starting parallel download of ${#SYNC_JOBS[@]} folders..."
pids=()
for gcs_source in "${!SYNC_JOBS[@]}"; do
    sync_folder "${gcs_source}" "${SYNC_JOBS[$gcs_source]}" &
    pids+=($!)
done

# Wait for all background jobs and track failures
failed=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        echo "A folder sync failed (pid: ${pid})" >&2
        failed=1
    fi
done

if [ "${failed}" -ne 0 ]; then
    echo "One or more folder syncs failed." >&2
    exit 1
fi

echo "All folders downloaded successfully."
