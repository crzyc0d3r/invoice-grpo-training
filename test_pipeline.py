"""Offline behavior checks; no provider credentials or remote resources."""
import json
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from dataset import make_rows, read_rows, write_data
from evaluate import evaluate
from reward import eval_content, score
from train_fireworks import launch


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.invoice = {"vendor": "Example", "date": "2024-01-01", "amount": 25.5, "currency": "USD"}

    def test_reward_tiers_and_json_boundaries(self):
        valid = json.dumps(self.invoice)
        cases = [(valid, 1), (' \n' + valid, 1), ('Sure! ' + valid, 0),
                 ('```json\n' + valid + '\n```', 0), ('null', .5), ('[]', .5),
                 ('{"amount":NaN}', 0), ('{"amount":Infinity}', 0),
                 ('{"a":1,"a":2}', 0), (valid + '{}', 0), (None, 0)]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(score(text), expected)
        for change in [{"amount": "25.5"}, {"amount": True}, {"amount": float('inf')},
                       {"vendor": 10}, {"extra": "not allowed"}]:
            self.assertLess(score(json.dumps(self.invoice | change)), 1)
        missing = self.invoice.copy()
        missing.pop('date')
        self.assertEqual(score(json.dumps(missing)), .5)
        self.assertEqual(score(json.dumps(self.invoice | {'amount': 10 ** 400})), 1)
        self.assertEqual(score(json.dumps(self.invoice).replace('25.5', '1e400')), .5)

    def test_format_reward_does_not_claim_semantic_accuracy(self):
        wrong = self.invoice | {"vendor": "Wrong", "date": "not a date", "currency": "XYZ"}
        self.assertEqual(score(json.dumps(wrong)), 1)

    def test_reasoning_is_only_removed_at_eval(self):
        valid = json.dumps(self.invoice)
        text = '<think>reasoning</think>' + valid
        self.assertEqual(score(text), 0)
        self.assertEqual(score(eval_content(text)), 1)
        self.assertEqual(score(eval_content('<think>unclosed' + valid)), 0)
        self.assertEqual(score(eval_content(valid + '</think>')), 0)

    def test_dataset_counts_disjoint_and_prompts_only(self):
        with tempfile.TemporaryDirectory() as directory:
            train, heldout = write_data(Path(directory))
            a, b = read_rows(train), read_rows(heldout)
            self.assertEqual((len(a), len(b)), (200, 50))
            self.assertFalse(set(map(json.dumps, a)) & set(map(json.dumps, b)))
            self.assertTrue(all('/no-think' in row['messages'][0]['content'] for row in a + b))
            self.assertTrue(all(set(row) == {'messages'} for row in a + b))
            train.write_text(json.dumps({'messages': [{'role': 'assistant', 'content': 'answer'}]}))
            with self.assertRaises(ValueError):
                read_rows(train)

    def test_eval_errors_stay_in_denominator(self):
        calls = iter([json.dumps(self.invoice), RuntimeError('provider body contains private data'), 'bad'])

        def complete(messages):
            result = next(calls)
            if isinstance(result, Exception):
                raise result
            return result

        result = evaluate(make_rows(3), complete)
        self.assertEqual(result['schema_valid_rate'], 1 / 3)
        self.assertEqual(result['count'], 3)
        self.assertEqual(result['results'][1]['error'], 'RuntimeError')
        self.assertNotIn('private', json.dumps(result))
        with self.assertRaises(ValueError):
            evaluate([], complete)

    def test_native_reward_is_connected_and_restored(self):
        original = lambda completion, row: -1
        recipe = SimpleNamespace(reward_fn=original)

        async def main(config):
            await asyncio.sleep(0)
            self.assertEqual(recipe.reward_fn(json.dumps(self.invoice), {}), 1)
            self.assertEqual(config, 'config')
            return {'complete': True}

        recipe.main = lambda config: asyncio.run(main(config))
        self.assertEqual(launch('config', recipe), {'complete': True})
        self.assertIs(recipe.reward_fn, original)

        async def failure(config):
            await asyncio.sleep(0)
            raise RuntimeError('failure')

        recipe.main = lambda config: asyncio.run(failure(config))
        with self.assertRaises(RuntimeError):
            launch('config', recipe)
        self.assertIs(recipe.reward_fn, original)


if __name__ == '__main__':
    unittest.main()
