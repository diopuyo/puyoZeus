"""原画の切り抜きと転記欄を同じ番号で保存する。"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from .metrics import formula, scan
from .frames import frames
from .storage import file_sha, read_json, validate_run, write_json

CARD_W, CARD_H = 680, 550
BOARD_SIZE = (192, 360)
SCORE_SIZE = (320, 65)
COLUMNS = 2
BOARD_RECTS = ((282, 160, 666, 880), (1258, 160, 1642, 880))
SCORE_RECTS = ((355, 890, 675, 955), (1253, 890, 1573, 955))
NEXT_RECTS = ((700, 155, 825, 400), (1095, 155, 1220, 400))


def samples(directory: Path, count: int) -> list[tuple[dict, list[list[str]]]]:
    if count < 1:
        raise ValueError('count は1以上')
    data = list(scan(directory))
    if not data:
        raise ValueError('0コマの実行には一覧画像を作れない')
    suspect = [i for i, (_, flags) in enumerate(data) if any(flags)]
    fixed = [round(i * (len(data)-1) / max(1, count-1)) for i in range(count)]
    indices = sorted(set((suspect[:count//2] + fixed)[:count]))
    return [data[i] for i in indices]


def draw_card(image: object, row: dict, flags: list[list[str]], number: int) -> object:
    from PIL import Image, ImageDraw
    card = Image.new('RGB', (CARD_W, CARD_H), '#f6f8fb')
    draw = ImageDraw.Draw(card)
    draw.text((12, 8), f'#{number:03d} frame={row["index"]} t={row["t"]:.3f}s', fill='black')
    for side in range(COLUMNS):
        x = side * (CARD_W // COLUMNS) + 10
        board = image.crop(BOARD_RECTS[side]).resize(BOARD_SIZE)
        card.paste(board, (x, 45))
        card.paste(image.crop(NEXT_RECTS[side]), (x+BOARD_SIZE[0]+5, 45))
        card.paste(image.crop(SCORE_RECTS[side]), (x, 415))
        f = formula(row, side)
        score = row['result'][('p1', 'p2')[side]].get('score')
        draw.text((x, 27), f'{side+1}P  score={score}', fill='black')
        draw.text((x, 485), f'formula: {f.get("left")} x {f.get("right")} = {f.get("product")}', fill='black')
        draw.text((x, 505), '\n'.join(flags[side]) or 'no rule flag / truth unknown',
                  fill='#b52828' if flags[side] else '#555555')
    return card


def decode_selected(clip: dict, selected: list) -> dict:
    import cv2
    import hashlib
    from PIL import Image
    wanted = {row['index']: row for row, _ in selected}
    images = {}
    for index, _, frame in frames(clip):
        if index not in wanted:
            continue
        if hashlib.sha256(frame.tobytes()).hexdigest() != wanted[index]['decoded_sha256']:
            raise ValueError(f'一覧画像の画素SHA不一致: frame={index} (1/{len(wanted)})')
        images[index] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if len(images) != len(wanted):
        raise RuntimeError(f'一覧画像の復号不足: {len(images)}/{len(wanted)}')
    return images


def review(directory: Path, output: Path, count: int) -> dict:
    import cv2
    from PIL import Image
    validate_run(directory)
    clip = read_json(directory / 'clip.json')
    if file_sha(Path(clip['path'])) != clip['clip_sha256']:
        raise ValueError('一覧画像の主入力SHA不一致 (1/1)')
    output.mkdir(parents=True, exist_ok=False)
    selected = samples(directory, count)
    sheet = Image.new('RGB', (CARD_W*COLUMNS, CARD_H*math.ceil(len(selected)/COLUMNS)), 'white')
    images = decode_selected(clip, selected)
    if images:
        with (output / 'transcription.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['number', 'frame', 't', 'side', 'flags', 'read_score', 'read_formula',
                             'truth_score', 'truth_formula', 'truth_next', 'truth_board', 'status', 'notes'])
            for number, (row, flags) in enumerate(selected, 1):
                image = images[row['index']]
                card = draw_card(image, row, flags, number)
                sheet.paste(card, (((number-1)%COLUMNS)*CARD_W, ((number-1)//COLUMNS)*CARD_H))
                for side, name in enumerate(('p1', 'p2')):
                    writer.writerow([number, row['index'], row['t'], side+1, ';'.join(flags[side]),
                        row['result'][name].get('score'), str(formula(row, side)), '', '', '', '', '不明', ''])
    sheet.save(output / 'contact_sheet.png')
    result = dict(frames=len(selected), side_frames=len(selected)*COLUMNS,
                  correct=0, unknown=len(selected)*COLUMNS, error=0)
    write_json(output / 'review.json', result)
    return dict(result, output=str(output))
