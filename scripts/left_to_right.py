import pandas as pd


def convert_to_left_side_view(input_path: str, output_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df_left_view = df.copy()

    # 1. החלפת כל התוכן בין עמודות left לעמודות right (כולל זוויות ואיברי פנים)
    swap_map = {}
    for col in df.columns:
        if "left" in col:
            right_col = col.replace("left", "right")
            if right_col in df.columns:
                swap_map[col] = right_col
                swap_map[right_col] = col

    for target_col, source_col in swap_map.items():
        df_left_view[target_col] = df[source_col]

    # 2. שיקוף ציר X של התמונה (1 - x) כדי שהראש יפנה שמאלה והגוף יימתח ימינה
    x_columns = [col for col in df_left_view.columns if col.endswith("_x")]
    df_left_view[x_columns] = 1.0 - df_left_view[x_columns]

    # שמירה לקובץ CSV חדש באותו מבנה בדיוק
    df_left_view.to_csv(output_path, index=False)
    return df_left_view


if __name__ == "__main__":
    convert_to_left_side_view(
        "test_video_partial_labels_nadir.csv", "test_video_left_side.csv"
    )