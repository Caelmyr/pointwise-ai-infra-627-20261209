from io import BytesIO
import unittest

from kilntrain.events import InputError, decode, wire_lines


class TestWire(unittest.TestCase):
    def test_skips_blank_records_without_losing_physical_offsets(self):
        source = BytesIO(b'\n{"op":"end"}\n  \r\n{"op":"end"}')
        results = list(wire_lines(source))
        self.assertEqual([line for line, _ in results], [2, 4])
        self.assertEqual(results[-1][1], b'{"op":"end"}')

    def test_byte_limit_fails_before_parsing_large_line(self):
        source = BytesIO(b'\n' + b' ' * 17000 + b'\n{"op":"end"}')
        with self.assertRaises(InputError) as caught:
            list(wire_lines(source))
        self.assertEqual(caught.exception.code, 'line_size')
        self.assertEqual(caught.exception.line, 2)

    def test_rejects_malformed_or_non_utf8_records(self):
        for record in (b'{', b'\xff', b'{"op":"end"}false'):
            with self.subTest(record=record), self.assertRaises(InputError) as caught:
                decode(record, None)
            self.assertEqual(caught.exception.code, 'json')

    def test_rejects_duplicate_and_unknown_fields(self):
        for record, code in ((b'{"op":"end","op":"begin"}', 'duplicate_field'),
                             (b'{"op":"end","pending":true}', 'fields')):
            with self.subTest(code=code), self.assertRaises(InputError) as caught:
                decode(record, None)
            self.assertEqual(caught.exception.code, code)

    def test_rejects_nonfinite_wire_number(self):
        for value in ('1e5000', 'NaN', '-Infinity'):
            raw = ('{"op":"score","features":[2],"id":"p","threshold":' + value + '}').encode()
            with self.subTest(value=value), self.assertRaisesRegex(InputError, 'threshold'):
                decode(raw, 1)

    def test_accepts_decimal_resolution_and_rejects_excess_precision(self):
        raw = b'{"op":"score","features":[2],"id":"p","threshold":0.0000000000000000010}'
        self.assertEqual(float(decode(raw, 1).threshold), 1e-18)
        with self.assertRaises(InputError) as caught:
            decode(raw.replace(b'0010', b'0001'), 1)
        self.assertEqual(caught.exception.code, 'precision')

    def test_exponent_limit_is_checked_for_positive_and_negative_values(self):
        for value in ('1e-3000000', '-5e-32768'):
            record = ('{"op":"score","features":[2],"id":"p","threshold":' + value + '}').encode()
            with self.subTest(value=value), self.assertRaises(InputError) as caught:
                decode(record, 1)
            self.assertEqual(caught.exception.code, 'precision')
