from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm

from utils.video import video_to_images

EXPI_SUBJECTS = ['acro1', 'acro2']
CHI3D_SUBJECTS = ['s02', 's03', 's04']
HI4D_SUBJECTS = ['.']

def main():
    subjects = None
    data_names = ["chi3d", "expi", "hi4d"]
    for data_name in data_names:
        print(f"Processing {data_name} data")
        if data_name == "chi3d":
            subjects = CHI3D_SUBJECTS
            data_name = "chi3d/train"
        elif data_name == "expi":
            subjects = EXPI_SUBJECTS
        elif data_name == "hi4d":
            subjects = HI4D_SUBJECTS

        for subj_name in subjects:
            vids_path = f'./data/videos/{data_name}/{subj_name}/videos'
            videos = sorted(Path(vids_path).glob('*.mp4'))
            for vid_file in tqdm(videos):
                vname = vid_file.stem.replace(" ", "_")
                output_folder = Path(vids_path).parent / 'images' / vname
                if output_folder.exists():
                    continue
                # The renderer indexes these images by source frame, not timestamp.
                # A failed extraction must not look complete on the next run.
                output_folder.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=output_folder.parent) as tmp:
                    frames = Path(tmp) / 'frames'
                    video_to_images(str(vid_file), img_folder=frames, fps=None, ext='jpg')
                    frames.rename(output_folder)


if __name__ == "__main__":
    main()
